"""
毎朝の判定を実行して、結果をスマホに通知する（GitHub Actions から毎朝6:40ごろに実行）
================================================================

  1. 今日が東証の休場日（土日・祝日・年末年始）なら何もしない
  2. daily_signal.py を実行（Yahooの取得失敗に備えて最大3回）
  3. 判定と注文を ntfy（https://ntfy.sh）で通知。失敗したときも通知する

通知先のトピック名は環境変数 NTFY_TOPIC（GitHubのSecretsに登録）。

手元で試すとき
  python notify.py --force                 # 休場日でも実行
  python notify.py --force --source csv    # 後ろの引数は daily_signal.py にそのまま渡す
"""
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import jpholiday

HERE = Path(__file__).resolve().parent
JST = dt.timezone(dt.timedelta(hours=9))


def is_trading_day(d):
    if d.weekday() >= 5 or jpholiday.is_holiday(d):
        return False
    return (d.month, d.day) not in [(12, 31), (1, 1), (1, 2), (1, 3)]


def send(title, message, tags, priority=3):
    topic = os.environ.get("NTFY_TOPIC")
    if not topic:
        print("（NTFY_TOPIC が未設定なので通知は送りません）")
        print(f"--- 通知の内容 ---\n{title}\n{message}")
        return
    body = json.dumps({"topic": topic, "title": title, "message": message,
                       "tags": tags, "priority": priority}).encode("utf-8")
    req = urllib.request.Request("https://ntfy.sh/", data=body,
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=30)


def main():
    args = [a for a in sys.argv[1:] if a != "--force"]
    today = dt.datetime.now(JST).date()
    if not is_trading_day(today) and "--force" not in sys.argv:
        print(f"{today} は東証の休場日なので判定しません")
        return

    for k in range(3):
        p = subprocess.run([sys.executable, str(HERE / "daily_signal.py"), *args],
                           capture_output=True, text=True, cwd=HERE)
        print(p.stdout)
        print(p.stderr, file=sys.stderr)
        if p.returncode == 0:
            break
        if k < 2:
            time.sleep(60)
    else:
        send("チャート分析AI：判定に失敗しました", (p.stderr or p.stdout)[-800:] +
             "\n\nGitHubのActionsのログを確認してください。今日は注文を見送るのが安全です。",
             ["warning"], 4)
        sys.exit(1)

    lines = [l.strip() for l in p.stdout.splitlines()]
    get = lambda key: next((l.split("：", 1)[1].strip() for l in lines if l.startswith(key)), "")
    decision = re.split(r"\s", get("★ 判定"))[0]
    order = get("★ 注文")
    warns = [l for l in lines if l.startswith("⚠")]

    title = f"{decision}：{order}"
    body = [l for l in lines if l.startswith("[")]                       # 銘柄・データの日付
    body += [l.lstrip("★ ") for l in lines if l.startswith("★ 判定") or l.startswith("★ 期待値")]
    body += [l for l in lines if l.startswith("内訳") or l.startswith("過去1年")]
    body += [l for l in lines if l.startswith("累積")]                    # フォワードテストの成績
    body += warns
    tags = ["chart_with_upwards_trend" if decision == "BUY" else "chart_with_downwards_trend"]
    if warns:
        tags.append("warning")
    send(title, "\n".join(body), tags, 3 if order == "何もしない" else 4)


if __name__ == "__main__":
    main()
