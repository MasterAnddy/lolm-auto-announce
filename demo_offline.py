"""Offline demo: run the real decision logic on one scripted match.

No Discord, OCR model, GPU, network or extra package is needed; only the
standard library and this project's pure-Python core modules are used. The
input is the OCR text that the live pipeline would produce, frame by frame.

    python demo_offline.py
"""

from __future__ import annotations

import re
import sys
from typing import TextIO

from cooldown_tracker import CooldownTracker
from hero_data import hero_by_id, hero_display_name
from match_lifecycle import DraftResetGate, MatchSequenceGate
from spell_parser import parse_spell_text, vote_all_results
from summoner_data import SPELL_DATA

LANGUAGE = "ja"
VOTE_RATIO = 0.40  # same default as the live pipeline (spell_parser.vote_all_results)
ENEMY_TEAM = ("Garen", "LeeSin", "Ahri", "Jhin", "Darius")
UNRESOLVED_HERO = "未确定英雄"  # value the parser uses when the hero is unclear

PHASE_NAMES = {
    "idle": "待機", "draft": "チャンピオン選択", "loading": "ロード",
    "game": "試合中", "result": "試合結果",
}


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def spell_name(spell: str) -> str:
    """Japanese display name of a spell (its katakana alias)."""
    for alias in SPELL_DATA[spell]["aliases"]:
        if re.search(r"[゠-ヿ]", alias):
            return alias
    return str(SPELL_DATA[spell]["english"])


def hero_name(english: str) -> str:
    hero = hero_by_id(english)
    return hero_display_name(hero, LANGUAGE) if hero else english


def show_lifecycle(out: TextIO) -> None:
    print("\n■ 1. 試合フェーズの判定（ノイズで逆戻りしない）", file=out)
    print("  画面ごとの判定はときどき誤ります。あり得ない遷移は採用しません。", file=out)
    steps = [
        ("queue", False, "マッチング待ち"),
        ("draft", False, "チャンピオン選択"),
        ("unknown", False, "判定できない画面"),
        ("queue", False, "選択画面のちらつき"),
        ("draft", False, "同じ選択画面の続き"),
        ("loading", True, "ロード画面（上下 2 列 × 5 枚を確認済み）"),
        ("draft", False, "ロード中に選択画面らしく見えたノイズ"),
        ("game", False, "試合開始"),
        ("scoreboard", False, "スコアボードを開いた"),
        ("loading", False, "試合中にロード画面らしく見えたノイズ"),
        ("result", False, "試合結果"),
        ("queue", False, "次のマッチング待ち"),
        ("draft", False, "次の試合のチャンピオン選択"),
    ]
    sequence = MatchSequenceGate()
    reset = DraftResetGate()
    for state, conclusive, label in steps:
        before = sequence.phase
        accepted = sequence.accept(state, conclusive=conclusive)
        if not accepted:
            verdict = f"却下（{PHASE_NAMES[before]}からは戻れない）"
        elif sequence.phase == before:
            verdict = f"受理（フェーズは{PHASE_NAMES[before]}のまま）"
        else:
            verdict = f"採用 → {PHASE_NAMES[sequence.phase]}"
        if accepted and reset.observe(state, conclusive=conclusive):
            verdict += "／前の試合の陣容をクリア"
        print(f"  {label:<24} {verdict}", file=out)
    print("  ※ 陣容のクリアは 1 回の選択画面につき 1 回だけです。", file=out)


def read_event(title: str, frames: list[str], tracker: CooldownTracker, out: TextIO) -> None:
    """Parse each frame, vote across frames, and start a timer only if safe."""
    print(f"\n  [{tracker.clock():>5.0f} 秒] {title}", file=out)
    frame_results: list[list[dict]] = []
    unresolved_spells: list[str] = []
    for number, text in enumerate(frames, start=1):
        parsed = parse_spell_text(text, LANGUAGE) if text else None
        shown = f"「{text}」" if text else "（文字なし）"
        if parsed is None:
            reading = "技能通知として読めない → 票にしない"
            frame_results.append([])
        elif parsed["hero"] == UNRESOLVED_HERO:
            reading = f"{spell_name(parsed['spell'])}は読めたが英雄が不確実 → 票にしない"
            unresolved_spells.append(parsed["spell"])
            frame_results.append([])
        else:
            reading = f"{hero_name(parsed['english'])}／{spell_name(parsed['spell'])}（一致度 {parsed['score']:.2f}）"
            frame_results.append([parsed])
        print(f"    F{number} {shown} → {reading}", file=out)

    voted = vote_all_results(frame_results, len(frames), VOTE_RATIO)
    if not voted:
        best = max((len(results) for results in frame_results), default=0)
        if unresolved_spells:
            print(f"    結果：英雄を確定できないため自動では計測せず、確認を依頼"
                  f"（「{spell_name(unresolved_spells[0])}の英雄を確認してください」）", file=out)
        elif best:
            votes = sum(1 for results in frame_results if results)
            print(f"    結果：{votes}/{len(frames)} フレームのみ（{VOTE_RATIO:.0%} 未満）→ 一瞬のちらつきとして不採用", file=out)
        else:
            print("    結果：採用なし", file=out)
        return
    for result in voted:
        english, spell = result["english"], result["spell"]
        label = f"{hero_name(english)}の{spell_name(spell)}"
        share = f"{result['votes']}/{result['frames']}（{result['confidence']:.0%}）"
        if not tracker.contains(english):
            print(f"    結果：投票 {share}。ただし{hero_name(english)}は敵の陣容にいない → 無視", file=out)
        elif tracker.trigger(english, spell):
            seconds = SPELL_DATA[spell]["base_cooldown_seconds"]
            print(f"    結果：投票 {share} ≥ {VOTE_RATIO:.0%} → 採用。{label}の計測開始（{seconds} 秒）", file=out)
        else:
            left = tracker.remaining_seconds(english, spell)
            print(f"    結果：{label}はすでに計測中（残り {left} 秒）→ 二重に開始しない", file=out)


def show_spell_events(tracker: CooldownTracker, clock: FakeClock, out: TextIO) -> None:
    print("\n■ 2. サモナースペル通知の読み取り（複数フレームの投票）", file=out)
    roster = "・".join(hero_name(english) for english in ENEMY_TEAM)
    print(f"  敵の陣容：{roster}", file=out)
    print(f"  同じ通知を 5 フレーム読み、{VOTE_RATIO:.0%} 以上で一致したときだけ採用します", file=out)
    print("  （録画ファイル解析モードと同じ投票関数）。", file=out)
    events = [
        (0, "ジンのフラッシュ（OCR の読み誤りを含む）", [
            "プレイヤー（アーリ） ジン－フラッシュ",
            "プレイヤー（アーリ） ジン－フラツシュ",
            "プレイヤー（アーリ） ジソ－フラッシュ",
            "プレイヤー（アーリ） ジン－フラッシュ",
            "",
        ]),
        (30, "ガレンのテレポート", ["ガレン－テレポート"] * 5),
        (40, "同じジンのフラッシュ通知がもう一度読まれた", ["プレイヤー（アーリ） ジン－フラッシュ"] * 5),
        (50, "1 フレームだけ見えた通知", ["", "", "ダリウス－ゴースト", "", ""]),
        (60, "英雄名がつぶれて読めない通知", ["？？－フラッシュ"] * 5),
        (70, "敵にいない英雄の通知", ["ルシアン－イグナイト"] * 5),
    ]
    for at, title, frames in events:
        clock.now = float(at)
        read_event(title, frames, tracker, out)
    print("\n  ※ ライブ監視ではフレームごとに読み、敵の赤字判定・重複除去・確認前の猶予時間で", file=out)
    print("    同じ方針（曖昧なら自動で確定しない）を守ります。", file=out)


def show_false_positive_guards(out: TextIO) -> None:
    print("\n■ 3. 似ている文字列を技能と誤認しない", file=out)
    cases = [
        ("Zeal", "ショップのアイテム名。ヒール（Heal）と 1 文字違い"),
        ("传送门", "マップ上の転送ゲート。テレポートではない"),
        ("TestIDghost", "テスト用のプレイヤー ID。ゴースト（Ghost）ではない"),
        ("プレイヤー（アーリ） ジン－フラ", "技能名が途中で切れている"),
    ]
    for text, reason in cases:
        result = parse_spell_text(text, LANGUAGE)
        verdict = "採用しない" if result is None else f"誤認：{result}"
        print(f"  「{text}」 {reason} → {verdict}", file=out)


def show_announcements(tracker: CooldownTracker, clock: FakeClock, out: TextIO) -> None:
    print("\n■ 4. 時間経過と音声通知（シミュレーション時刻）", file=out)
    schedule: list[tuple[float, str]] = []
    for english in ENEMY_TEAM:
        for spell in SPELL_DATA:
            deadline = tracker.deadline(english, spell)
            if deadline is None:
                continue
            label = f"{hero_name(english)}の{spell_name(spell)}"
            started = deadline - SPELL_DATA[spell]["base_cooldown_seconds"]
            schedule += [
                (started, f"{label}、計測開始"),
                (deadline - 30, f"{label}、残り 30 秒"),
                (deadline, f"{label}、使用可能"),
            ]
    for at, message in sorted(schedule):
        clock.now = at
        print(f"  {at:>5.0f} 秒  🔊 {message}", file=out)
    clock.now = max(at for at, _ in schedule)
    active = [english for english in ENEMY_TEAM for spell in SPELL_DATA if tracker.is_active(english, spell)]
    print(f"  {clock.now:>5.0f} 秒  計測中の技能：{len(active)} 件", file=out)
    print("  ※ 実アプリでは本機または Discord ボイスチャンネルで読み上げます（既定は中国語音声）。", file=out)


def main(out: TextIO | None = None) -> int:
    out = out or sys.stdout
    print("=== LOLM Auto Announce オフラインデモ ===", file=out)
    print("Discord・OCR モデル・GPU は使いません。実際の判断ロジックに、", file=out)
    print("1 試合分の OCR 文字列をフレーム順に入力します。", file=out)
    show_lifecycle(out)
    clock = FakeClock()
    tracker = CooldownTracker(clock)
    tracker.set_roster([hero_by_id(english) for english in ENEMY_TEAM])
    show_spell_events(tracker, clock, out)
    show_false_positive_guards(out)
    show_announcements(tracker, clock, out)
    print("\n方針：読み取りが曖昧なときは自動で確定せず、人の確認に回します。", file=out)
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
