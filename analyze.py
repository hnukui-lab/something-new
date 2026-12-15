"""日本株の監視銘柄の日足から、反発サインと短いトレンド見通しを作る。

GitHub Actions で平日の大引け後に実行され、reports/YYYY-MM-DD.md と README.md を更新する。
売買の推奨ではなく、チャートから読める事実だけを書く。
"""
from __future__ import annotations

import csv
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

JST = timezone(timedelta(hours=9))
ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"


# ---------------------------------------------------------------- データ取得
def load_tickers() -> list[tuple[str, str]]:
    with open(ROOT / "tickers.csv", encoding="utf-8") as f:
        return [(r["code"].strip(), r["name"].strip()) for r in csv.DictReader(f) if r["code"].strip()]


def fetch(code: str) -> pd.DataFrame | None:
    """Yahoo Finance から約6か月分の日足を取る（分割は調整済み、配当は未調整）。"""
    import yfinance as yf

    for attempt in range(4):
        try:
            df = yf.Ticker(f"{code}.T").history(period="6mo", interval="1d", auto_adjust=False)
            if df is not None and not df.empty:
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
                df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
                df = df[~df.index.duplicated(keep="last")]
                # 四本値が不自然な行（始値・終値が高値〜安値の外）は除く
                ok = (df.High >= df[["Open", "Close"]].max(axis=1)) & (df.Low <= df[["Open", "Close"]].min(axis=1))
                return df[ok & (df.Volume >= 0)]
        except Exception as e:  # noqa: BLE001
            print(f"[{code}] 取得失敗 {attempt + 1}回目: {e}", file=sys.stderr)
        time.sleep(3 * (attempt + 1))
    return None


# ---------------------------------------------------------------- 計算
def clusters(values: list[float], tol: float = 0.015) -> list[tuple[float, float, int]]:
    """互いに tol 以内でそろっている価格帯（2回以上）を (下限, 上限, 回数) で返す。"""
    vs = sorted(values)
    out, i = [], 0
    while i < len(vs):
        j = i
        while j + 1 < len(vs) and vs[j + 1] <= vs[i] * (1 + tol):
            j += 1
        if j > i:
            out.append((vs[i], vs[j], j - i + 1))
            i = j + 1
        else:
            i += 1
    return out


@dataclass
class Result:
    code: str
    name: str
    ok: bool = False
    note: str = ""
    date: str = ""
    close: float = 0.0
    chg: float = 0.0
    phase: str = ""
    ma5_vs_25: str = ""
    vol_ratio: float = 0.0
    R: tuple[float, float] | None = None
    S: tuple[float, float] | None = None
    candle: str = ""
    flow: str = ""
    flow_pct: float = 0.0
    pos_label: str = ""
    spike_days: list[str] = field(default_factory=list)
    signals: list[str] = field(default_factory=list)
    outlook: str = ""
    short_data: bool = False


def analyze(code: str, name: str, df: pd.DataFrame | None, today: pd.Timestamp) -> Result:
    r = Result(code, name)    
    if df is not None:
        df = df[df.index <= today]  # 日付指定のとき、それより後の行は使わない
    if df is None or df.empty:
        r.note = "データ取得不可"
        return r
    if df.index[-1] != today:
        r.note = f"データ取得不可（最新が{df.index[-1]:%m/%d}）"
        return r
    if len(df) < 2:
        r.note = "データ不足"
        return r

    df = df.copy()
    c, o, h, l, v = df.Close, df.Open, df.High, df.Low, df.Volume
    t = df.iloc[-1]
    y = df.iloc[-2]
    r.ok = True
    r.date = f"{today:%m/%d}"
    r.close = float(t.Close)
    r.chg = (t.Close / y.Close - 1) * 100

    # 移動平均と局面
    ma5 = c.rolling(5).mean()
    ma25 = c.rolling(25).mean()
    r.short_data = len(df) < 35
    if not r.short_data:
        slope = (ma25.iloc[-1] / ma25.iloc[-11] - 1) * 100
        r.phase = "上向き" if slope > 1 else "下向き" if slope < -1 else "横ばい"
        r.ma5_vs_25 = "5日線＞25日線" if ma5.iloc[-1] > ma25.iloc[-1] else "5日線＜25日線"
        avg_vol = v.iloc[-26:-1].mean()
    else:  # 上場まもない銘柄は 5日線と20日線で代用
        ma20 = c.rolling(20).mean()
        if len(df) >= 20:
            r.phase = "（短期）" + ("上" if t.Close > ma20.iloc[-1] else "下") + "／20日線"
        else:
            r.phase = "データ不足"
        r.ma5_vs_25 = ""
        avg_vol = v.iloc[:-1].tail(25).mean()
    r.vol_ratio = float(t.Volume / avg_vol) if avg_vol else 0.0

    # 抵抗線・支持線（直近40営業日、当日を除く）
    w = df.iloc[-41:-1]
    # 支持：下限が終値以下の帯のうち一番近いもの。抵抗：下限が終値より上の帯のうち一番近いもの
    up = [(a, b) for a, b, _ in clusters(w.High.tolist()) if a > t.Close]
    dn = [(a, b) for a, b, _ in clusters(w.Low.tolist()) if a <= t.Close]
    if up:
        r.R = min(up, key=lambda x: x[0])
    if dn:
        r.S = max(dn, key=lambda x: x[0])

    # ローソク足
    rng = t.High - t.Low
    body = abs(t.Close - t.Open)
    upper = t.High - max(t.Open, t.Close)
    lower = min(t.Open, t.Close) - t.Low
    color = "陽線" if t.Close > t.Open else "陰線" if t.Close < t.Open else "十字線"
    shape = []
    if rng > 0 and lower >= 2 * body and lower >= 0.4 * rng:
        shape.append("長い下ヒゲ")
    if rng > 0 and upper >= 2 * body and upper >= 0.4 * rng:
        shape.append("長い上ヒゲ")
    r.candle = color + ("（" + "・".join(shape) + "）" if shape else "")

    # 出来高の向き（直近10営業日）
    d10 = df.iloc[-11:]
    diff = d10.Close.diff().iloc[1:]
    vol10 = d10.Volume.iloc[1:]
    U, D = vol10[diff > 0].sum(), vol10[diff < 0].sum()
    r.flow_pct = U / (U + D) * 100 if (U + D) else 50
    r.flow = "買い優勢" if r.flow_pct >= 60 else "売り優勢" if r.flow_pct <= 40 else "拮抗"
    pos = (t.Close - t.Low) / rng if rng else 0.5
    r.pos_label = "高値引け寄り" if pos >= 0.7 else "安値引け寄り" if pos <= 0.3 else ""
    base = v.iloc[:-10].tail(25).mean() if len(v) > 12 else v.mean()
    r.spike_days = [f"{d:%m/%d}" for d, x in vol10.items() if base and x >= 2.5 * base]

    # ---------- 反発サイン（下げてきた銘柄に限る） ----------
    fell = len(c) >= 6 and (c.iloc[-2] < c.iloc[-6] or (not r.short_data and t.Close < ma25.iloc[-1]))
    sig = []
    if fell:
        near_s = r.S is not None and t.Low <= max(r.S[1], r.S[0] * 1.015)
        if "長い下ヒゲ" in r.candle and pos >= 0.5 and (near_s or t.Low <= l.iloc[-21:-1].min()):
            sig.append("A 支持線付近（または直近安値更新後）で長い下ヒゲ")
        if y.Close < y.Open and t.Close > t.Open and t.Open <= y.Close and t.Close >= y.Open:
            sig.append("B 陽の包み足（前日の陰線を包む）")
        if t.Close > t.Open and r.vol_ratio >= 1.5 and pos >= 0.7:
            sig.append(f"C 出来高{r.vol_ratio:.1f}倍の陽線で高値引け寄り")
    if not r.short_data and r.phase == "上向き":
        m = ma25.iloc[-1]
        if t.Low <= m * 1.01 and t.Close > m and t.Close >= t.Open:
            sig.append("D 上向きの25日線で押し目から反発")
    r.signals = sig

    # ---------- 短い見通し ----------
    parts = []
    if r.short_data:
        parts.append("上場から日が浅く、短期線で判断")
    elif r.phase == "上向き":
        parts.append("上昇基調" + ("" if "＞" in r.ma5_vs_25 else "だが短期は調整中"))
    elif r.phase == "下向き":
        parts.append("下落基調" + ("、短期は戻りの動き" if "＞" in r.ma5_vs_25 else ""))
    else:
        parts.append("もみ合い")
    if r.S:
        ds = (r.S[0] / t.Close - 1) * 100
        parts.append(f"支持{fmt(r.S[0])}〜{fmt(r.S[1])}（{ds:+.1f}%）")
    else:
        parts.append("下に目立つ支持線なし")
    if r.R:
        dr = (r.R[0] / t.Close - 1) * 100
        parts.append(f"抵抗{fmt(r.R[0])}〜{fmt(r.R[1])}（{dr:+.1f}%）")
    r.outlook = "・".join(parts[:1]) + "。" + "、".join(parts[1:])
    return r


def fmt(x: float) -> str:
    return f"{x:,.1f}" if x != int(x) else f"{int(x):,}"


# ---------------------------------------------------------------- 出力
def flow_text(r: Result) -> str:
    s = f"出来高：{r.flow}（上げ日{r.flow_pct:.0f}%）"
    if r.pos_label:
        s += "・" + r.pos_label
    if r.spike_days:
        s += f"（{'・'.join(r.spike_days)}の急増日を含む）"
    return s


def render(today: pd.Timestamp, results: list[Result]) -> str:
    wd = "月火水木金土日"[today.weekday()]
    lines = [f"# 反発サイン監視 {today:%Y-%m-%d}（{wd}）", ""]
    lines.append("> チャートから読める事実と見通しです。売買の推奨ではありません。")
    lines.append("")
    sig = [r for r in results if r.ok and r.signals]
    lines.append(f"## (1) 反発の形が出た銘柄：{len(sig)}件")
    lines.append("")
    if not sig:
        lines.append("今日はありません。")
    for r in sig:
        lines.append(f"- **{r.code} {r.name}** 終値{fmt(r.close)}（{r.chg:+.1f}%） 25日線{r.phase or '—'}")
        for s in r.signals:
            lines.append(f"  - {s}")
        lines.append(f"  - {r.candle}、{flow_text(r)}")
    lines.append("")
    lines.append("## (2) 全銘柄の見通し")
    lines.append("")
    lines.append("| 銘柄 | 終値 | 前日比 | 25日線 | 見通し | 出来高 |")
    lines.append("|---|---:|---:|---|---|---|")
    for r in results:
        if not r.ok:
            lines.append(f"| {r.code} {r.name} | — | — | — | {r.note} | — |")
            continue
        mark = " ★" if r.signals else ""
        lines.append(
            f"| {r.code} {r.name}{mark} | {fmt(r.close)} | {r.chg:+.1f}% | {r.phase} | {r.outlook} | "
            f"{flow_text(r).replace('出来高：', '')}・当日{r.vol_ratio:.1f}倍 |"
        )
    lines.append("")
    lines.append("<details><summary>サインの見方</summary>\n")
    lines.append("- A：下げてきた銘柄が支持線付近で売られた後に買い戻され、長い下ヒゲで終えた")
    lines.append("- B：前日の陰線を、今日の陽線がすっぽり包んだ（売りの勢いが弱まった形）")
    lines.append("- C：普段の1.5倍以上の出来高を伴う陽線で、高値近くで引けた")
    lines.append("- D：上向きの25日線まで下げたところで跳ね返した")
    lines.append("- 出来高の向き：直近10日で、上げた日の出来高が60%以上なら買い優勢、40%以下なら売り優勢")
    lines.append("- 支持・抵抗：直近40営業日の安値・高値で、1.5%以内に2回以上そろった価格帯")
    lines.append("\n</details>")
    lines.append("")
    lines.append(f"<sub>データ：Yahoo Finance（yfinance）。作成 {datetime.now(JST):%Y-%m-%d %H:%M} JST</sub>")
    return "\n".join(lines) + "\n"


def update_readme(today_md: str) -> None:
    files = sorted(REPORTS.glob("*.md"), reverse=True)[:20]
    past = "\n".join(f"- [{p.stem}](reports/{p.name})" for p in files)
    body = today_md + "\n---\n\n## 過去のレポート\n\n" + past + "\n\n" + \
        "監視銘柄は [tickers.csv](tickers.csv) を編集すると変えられます。\n"
    (ROOT / "README.md").write_text(body, encoding="utf-8")


def main() -> int:
    now = datetime.now(JST)
    today = pd.Timestamp(os.environ.get("TARGET_DATE") or now.strftime("%Y-%m-%d"))
    out = REPORTS / f"{today:%Y-%m-%d}.md"
    if out.exists() and not os.environ.get("FORCE"):
        print("今日のレポートは作成済み")
        return 0
    if today.weekday() >= 5:
        print("休場日のため確認なし")
        return 0

    results = []
    for code, name in load_tickers():
        df = fetch(code)
        results.append(analyze(code, name, df, today))
        time.sleep(0.5)

    if not any(r.ok for r in results):
        print("本日の取引データなし（祝日、またはまだ反映されていない）")
        return 0

    md = render(today, results)
    REPORTS.mkdir(exist_ok=True)
    out.write_text(md, encoding="utf-8")
    update_readme(md)
    n = sum(1 for r in results if r.ok and r.signals)
    names = "、".join(r.name for r in results if r.ok and r.signals)
    Path(os.environ.get("GITHUB_OUTPUT", os.devnull)).open("a").write(
        f"report={out.relative_to(ROOT)}\ntitle=反発サイン {today:%m/%d}：{n}件" + (f"（{names}）" if names else "") + "\n"
    )
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
