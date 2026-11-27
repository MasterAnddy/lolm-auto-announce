from __future__ import annotations

import unittest

from discord_voice import DiscordVoiceBot, DiscordVoiceConfig


class _FakeVoiceClient:
    def __init__(self, channel) -> None:
        self.channel = channel
        self.disconnected = False
        self.moved_to = None

    def is_connected(self) -> bool:
        return not self.disconnected

    async def disconnect(self, force: bool = True):
        self.disconnected = True

    async def move_to(self, channel):
        self.channel = channel
        self.moved_to = channel


class _FakeGuild:
    def __init__(self, guild_id: int) -> None:
        self.id = guild_id


class _FakeChannel:
    def __init__(self, channel_id: int, guild_id: int = 1) -> None:
        self.id = channel_id
        self.guild = _FakeGuild(guild_id)
        self.sent: list[dict] = []
        self.connect_count = 0

    async def connect(self, reconnect: bool = True):
        self.connect_count += 1
        return _FakeVoiceClient(self)

    async def send(self, **kwargs):
        self.sent.append(kwargs)
        return _FakeMessage(kwargs)


class _FakeMessage:
    def __init__(self, sent: dict) -> None:
        self.sent = sent
        self.edits: list[dict] = []

    async def edit(self, **kwargs):
        self.edits.append(kwargs)


class _FakeClient:
    def __init__(self, channel) -> None:
        self.channel = channel

    def get_channel(self, _channel_id: int):
        return self.channel

    async def fetch_channel(self, _channel_id: int):
        return self.channel


class DiscordVoiceAnnouncementTests(unittest.IsolatedAsyncioTestCase):
    async def test_joining_voice_announces_connection(self) -> None:
        bot = DiscordVoiceBot()
        bot.config.voice_channel_id = "12345"
        bot.client = _FakeClient(_FakeChannel(12345))
        announcements: list[str] = []

        async def remember(text: str) -> None:
            announcements.append(text)

        bot._speak = remember
        await bot._connect_voice()

        self.assertTrue(bot.connected)
        self.assertFalse(bot.connecting)
        self.assertEqual(announcements, ["语音播报已连接"])

    async def test_switching_to_another_guild_disconnects_before_joining(self) -> None:
        bot = DiscordVoiceBot()
        old_channel = _FakeChannel(11111, guild_id=100)
        new_channel = _FakeChannel(22222, guild_id=200)
        old_voice = _FakeVoiceClient(old_channel)
        bot.voice_client = old_voice
        bot.config.voice_channel_id = "22222"
        bot.client = _FakeClient(new_channel)
        announcements: list[str] = []

        async def remember(text: str) -> None:
            announcements.append(text)

        bot._speak = remember
        await bot._connect_voice()

        self.assertTrue(old_voice.disconnected)
        self.assertEqual(new_channel.connect_count, 1)
        self.assertIs(bot.voice_client.channel, new_channel)
        self.assertTrue(bot.connected)
        self.assertEqual(announcements, ["语音播报已连接"])

    async def test_remote_confirmation_posts_buttons_and_can_finish_without_disabling_local(self) -> None:
        bot = DiscordVoiceBot()
        bot.config = DiscordVoiceConfig(
            bot_token="test-token",
            enabled=False,
            confirmations_enabled=True,
        )
        bot.set_confirmation_channel("24680")
        channel = _FakeChannel(24680)
        bot.client = _FakeClient(channel)
        events: list[dict] = []
        bot.set_confirmation_callback(events.append)

        await bot._send_confirmation({
            "id": "review-1",
            "spell": "闪现",
            "ocr_text": "未知英雄—闪现",
            "detected_at": "20:30:00",
            "evidence_jpeg": b"jpeg-bytes",
            "candidates": [
                {"id": "Jhin", "name": "戏命师"},
                {"id": "Garen", "name": "盖伦"},
            ],
            "hero_catalog": [
                {"id": "Jhin", "name": "戏命师", "aliases": ["Jhin", "烬"]},
                {"id": "Garen", "name": "盖伦", "aliases": ["Garen"]},
            ],
        })

        self.assertEqual(len(channel.sent), 1)
        view = channel.sent[0]["view"]
        self.assertEqual(
            [item.label for item in view.children],
            ["戏命师", "盖伦", "其他英雄（输入名称）", "不是敌方 / 忽略"],
        )
        self.assertIn("file", channel.sent[0])
        self.assertEqual(events[-1]["kind"], "posted")

        message, _view = bot._confirmation_messages["review-1"]
        await bot._complete_confirmation("review-1", "已由本地软件确认")
        self.assertTrue(all(item.disabled for item in view.children))
        self.assertEqual(message.edits[-1]["content"], "已由本地软件确认")

    def test_remote_confirmation_can_connect_bot_without_voice(self) -> None:
        bot = DiscordVoiceBot()
        bot.config = DiscordVoiceConfig(
            bot_token="test-token",
            enabled=False,
            confirmations_enabled=True,
        )
        bot.set_confirmation_channel("13579")

        self.assertTrue(bot.has_client_config())
        self.assertFalse(bot.has_config())


if __name__ == "__main__":
    unittest.main()
