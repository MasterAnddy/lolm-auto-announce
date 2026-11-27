from __future__ import annotations

import asyncio, io, json, tempfile, threading, uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "data" / "discord_voice_config.json"

@dataclass
class DiscordVoiceConfig:
    bot_token: str = ""
    voice_channel_id: str = ""
    voice: str = "zh-CN-XiaoxiaoNeural"
    enabled: bool = False
    local_enabled: bool = False
    confirmations_enabled: bool = True

class DiscordVoiceBot:
    def __init__(self) -> None:
        self.config = self.load_config(); self.loop = None; self.thread = None
        self.client: Any = None; self.voice_client: Any = None
        self.connected = False; self.client_ready = False; self.connecting = False; self.last_error = ""
        self.confirmation_channel_id = ""; self.confirmation_last_error = ""
        self._confirmation_callback: Callable[[dict[str, Any]], None] | None = None
        self._confirmation_messages: dict[str, tuple[Any, Any]] = {}
        self._lock = threading.Lock()

    def load_config(self) -> DiscordVoiceConfig:
        try: data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError): data = {}
        return DiscordVoiceConfig(
            bot_token=str(data.get("bot_token", "")).strip(),
            voice_channel_id=str(data.get("voice_channel_id", "")).strip(),
            voice=str(data.get("voice", "zh-CN-XiaoxiaoNeural")).strip() or "zh-CN-XiaoxiaoNeural",
            enabled=bool(data.get("enabled", False)),
            local_enabled=bool(data.get("local_enabled", False)),
            # This installation explicitly supports remote confirmation. Old
            # config files have no key, so keep it enabled by default while
            # still requiring a token and destination before sending anything.
            confirmations_enabled=bool(data.get("confirmations_enabled", True)),
        )

    def save_config(self, config: DiscordVoiceConfig) -> None:
        self.config = config; CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(json.dumps(asdict(config), ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def dependencies_ready() -> tuple[bool, str]:
        try:
            import discord, edge_tts, imageio_ffmpeg  # noqa: F401
        except ImportError as exc: return False, f"缺少语音依赖：{exc.name}"
        return True, ""

    def has_config(self) -> bool: return bool(self.config.bot_token and self.config.voice_channel_id.isdigit())

    def set_confirmation_channel(self, channel_id: str) -> None:
        self.confirmation_channel_id = str(channel_id or "").strip()

    def set_confirmation_callback(self, callback: Callable[[dict[str, Any]], None] | None) -> None:
        self._confirmation_callback = callback

    def has_client_config(self) -> bool:
        voice_ready = self.config.enabled and self.config.voice_channel_id.isdigit()
        confirmation_ready = (
            self.config.confirmations_enabled and self.confirmation_channel_id.isdigit()
        )
        return bool(self.config.bot_token and (voice_ready or confirmation_ready))

    def is_voice_connected(self) -> bool:
        """Return whether the Bot is in the currently selected voice channel."""
        voice_client = self.voice_client
        if voice_client is None:
            self.connected = False
            return False
        try:
            transport_connected = bool(voice_client.is_connected())
        except Exception:
            transport_connected = False
        current_channel = getattr(voice_client, "channel", None)
        current_channel_id = str(getattr(current_channel, "id", ""))
        target_channel_id = str(self.config.voice_channel_id or "")
        connected = bool(
            transport_connected and
            target_channel_id.isdigit() and
            current_channel_id == target_channel_id
        )
        self.connected = connected
        if connected:
            self.connecting = False
        return connected

    def connect_async(self) -> bool:
        ok, message = self.dependencies_ready()
        if not ok: self.last_error = message; return False
        if not self.config.bot_token:
            self.last_error = "请先设置 Bot Token。"; return False
        if not self.has_client_config():
            self.last_error = "请启用语音或远程确认，并填写对应的频道 ID。"; return False
        with self._lock:
            loop_ready = bool(
                self.loop and
                not self.loop.is_closed() and
                self.client_ready
            )
            if loop_ready:
                # The selected saved profile may point at a different voice
                # channel. Reuse the running Discord client and move there.
                if self.config.enabled and self.config.voice_channel_id.isdigit():
                    if self.is_voice_connected() or self.connecting:
                        return True
                    self.last_error = ""; self.connecting = True
                    try:
                        asyncio.run_coroutine_threadsafe(self._connect_voice(), self.loop)
                    except (RuntimeError, AttributeError) as exc:
                        self.last_error = str(exc); self.connecting = False
                        return False
                return True
            if self.thread and self.thread.is_alive(): return True
            self.last_error = ""; self.connecting = True; self.thread = threading.Thread(target=self._run_loop, daemon=True); self.thread.start()
        return True

    def disconnect_async(self) -> None:
        if self.loop: asyncio.run_coroutine_threadsafe(self._disconnect(), self.loop)

    def speak_async(self, text: str) -> None:
        if self.loop and self.connected and self.config.enabled: asyncio.run_coroutine_threadsafe(self._speak(text), self.loop)

    def test_async(self) -> None:
        if self.loop and self.connected: asyncio.run_coroutine_threadsafe(self._speak("语音播报测试成功"), self.loop)

    def request_confirmation_async(self, payload: dict[str, Any]) -> bool:
        """Post an interactive review card without affecting the local review UI."""
        if not self.config.confirmations_enabled:
            return False
        if not self.confirmation_channel_id.isdigit():
            self.confirmation_last_error = "尚未配置远程确认频道 ID"
            return False
        if not self.loop or not self.client_ready:
            self.confirmation_last_error = "Discord Bot 尚未连接"
            return False
        future = asyncio.run_coroutine_threadsafe(self._send_confirmation(dict(payload)), self.loop)

        def finished(task) -> None:
            try:
                task.result()
            except Exception as exc:  # pragma: no cover - depends on Discord network
                self.confirmation_last_error = str(exc)
                self._emit_confirmation({
                    "kind": "failed",
                    "id": str(payload.get("id") or ""),
                    "error": str(exc),
                })

        future.add_done_callback(finished)
        return True

    def complete_confirmation_async(self, review_id: str, message: str) -> None:
        if self.loop and self.client_ready:
            asyncio.run_coroutine_threadsafe(
                self._complete_confirmation(str(review_id), str(message)),
                self.loop,
            )

    def _run_loop(self) -> None:
        self.loop = asyncio.new_event_loop(); asyncio.set_event_loop(self.loop); self.loop.run_until_complete(self._start_client())

    async def _start_client(self) -> None:
        import discord
        self.client = discord.Client(intents=discord.Intents.default())
        @self.client.event
        async def on_ready() -> None:
            self.client_ready = True; self.last_error = ""
            if self.config.enabled and self.config.voice_channel_id.isdigit():
                self.connecting = True
                await self._connect_voice()
            else:
                self.connecting = False
        try: await self.client.start(self.config.bot_token)
        except Exception as exc:
            self.last_error = str(exc); self.connected = self.client_ready = self.connecting = False

    async def _connect_voice(self) -> None:
        self.connecting = True
        try:
            channel = self.client.get_channel(int(self.config.voice_channel_id)) or await self.client.fetch_channel(int(self.config.voice_channel_id))
            if self.voice_client and self.voice_client.is_connected():
                current_channel = getattr(self.voice_client, "channel", None)
                channel_changed = str(getattr(current_channel, "id", "")) != self.config.voice_channel_id
                if channel_changed:
                    current_guild = str(getattr(getattr(current_channel, "guild", None), "id", ""))
                    target_guild = str(getattr(getattr(channel, "guild", None), "id", ""))
                    if current_guild and target_guild and current_guild != target_guild:
                        # discord.py can move a voice client only inside the
                        # same guild.  A saved profile may point to a completely
                        # different server, so disconnect the old guild first
                        # and establish a fresh VoiceClient in the new one.
                        await self.voice_client.disconnect(force=True)
                        self.voice_client = None
                    else:
                        await self.voice_client.move_to(channel)
                if self.voice_client and self.voice_client.is_connected():
                    self.connected = True; self.connecting = False; self.last_error = ""
                    if channel_changed:
                        await self._speak("语音播报已连接")
                    return
            self.voice_client = await channel.connect(reconnect=True); self.connected = True; self.connecting = False; self.last_error = ""
            await self._speak("语音播报已连接")
        except Exception as exc: self.last_error = str(exc); self.connected = self.connecting = False

    async def _disconnect(self) -> None:
        try:
            if self.voice_client and self.voice_client.is_connected(): await self.voice_client.disconnect(force=True)
            if self.client: await self.client.close()
        finally:
            self.connected = self.client_ready = self.connecting = False
            self._confirmation_messages.clear()

    def _emit_confirmation(self, payload: dict[str, Any]) -> None:
        callback = self._confirmation_callback
        if callback is None:
            return
        try:
            callback(dict(payload))
        except Exception as exc:
            self.confirmation_last_error = str(exc)

    @staticmethod
    def _disable_view(view: Any) -> None:
        for child in getattr(view, "children", ()): child.disabled = True

    async def _send_confirmation(self, payload: dict[str, Any]) -> None:
        import discord

        review_id = str(payload.get("id") or "")
        if not review_id or review_id in self._confirmation_messages:
            return
        channel_id = int(self.confirmation_channel_id)
        channel = self.client.get_channel(channel_id) or await self.client.fetch_channel(channel_id)
        if not hasattr(channel, "send"):
            raise RuntimeError("远程确认目标不是可发送消息的 Discord 频道")

        spell = str(payload.get("spell") or "召唤师技能")
        ocr_text = str(payload.get("ocr_text") or "未读到英雄名")
        detected_at = str(payload.get("detected_at") or "")
        candidates = [
            item for item in payload.get("candidates", [])
            if isinstance(item, dict) and item.get("id") and item.get("name")
        ][:5]
        hero_catalog = [
            item for item in payload.get("hero_catalog", [])
            if isinstance(item, dict) and item.get("id") and item.get("name")
        ]

        def normalized_hero_name(value: Any) -> str:
            return "".join(character for character in str(value or "").casefold() if character.isalnum())

        hero_lookup: dict[str, dict[str, Any]] = {}
        ambiguous: set[str] = set()
        for hero in hero_catalog:
            values = [hero.get("id"), hero.get("name"), *(hero.get("aliases") or ())]
            for value in values:
                key = normalized_hero_name(value)
                if not key:
                    continue
                existing = hero_lookup.get(key)
                if existing and existing.get("id") != hero.get("id"):
                    ambiguous.add(key)
                    continue
                hero_lookup[key] = hero
        for key in ambiguous:
            hero_lookup.pop(key, None)
        embed = discord.Embed(
            title=f"需要确认敌方英雄 · {spell}",
            description="本地软件仍可同时处理；这里和本地任意一端先确认即可。",
            color=0xEF4444,
        )
        embed.add_field(name="检测时间", value=detected_at or "刚刚", inline=True)
        embed.add_field(name="OCR 原文", value=ocr_text[:900] or "（空）", inline=False)
        if candidates:
            embed.add_field(
                name="当前敌方候选",
                value=" / ".join(str(item["name"]) for item in candidates),
                inline=False,
            )
        else:
            embed.add_field(
                name="当前敌方候选",
                value="阵容尚未恢复，请暂时使用本地完整英雄列表确认。",
                inline=False,
            )

        owner = self

        class ConfirmationView(discord.ui.View):
            def __init__(self) -> None:
                super().__init__(timeout=600)
                for hero in candidates:
                    hero_id = str(hero["id"]); hero_name = str(hero["name"])
                    button = discord.ui.Button(label=hero_name[:80], style=discord.ButtonStyle.primary)

                    async def choose(interaction, selected_id=hero_id, selected_name=hero_name) -> None:
                        await self.resolve(interaction, "confirm", selected_id, selected_name)

                    button.callback = choose
                    self.add_item(button)
                if hero_lookup:
                    other = discord.ui.Button(
                        label="其他英雄（输入名称）",
                        style=discord.ButtonStyle.secondary,
                    )

                    async def choose_other(interaction) -> None:
                        parent_view = self

                        class HeroNameModal(discord.ui.Modal, title="输入英雄名称"):
                            hero_name = discord.ui.TextInput(
                                label="中文名或英文名",
                                placeholder="例如：盖伦 / Garen",
                                max_length=80,
                            )

                            async def on_submit(modal_self, modal_interaction) -> None:
                                matched = hero_lookup.get(
                                    normalized_hero_name(modal_self.hero_name.value)
                                )
                                if not matched:
                                    await modal_interaction.response.send_message(
                                        "没有找到这个英雄，请检查名称后重试；本地完整英雄列表仍可使用。",
                                        ephemeral=True,
                                    )
                                    return
                                accepted, text = await parent_view.claim(
                                    modal_interaction,
                                    "confirm",
                                    str(matched["id"]),
                                    str(matched["name"]),
                                )
                                await modal_interaction.response.send_message(text, ephemeral=True)
                                entry = owner._confirmation_messages.pop(review_id, None)
                                owner._disable_view(parent_view)
                                if entry:
                                    message, _view = entry
                                    try:
                                        await message.edit(content=text, view=parent_view)
                                    except Exception as exc:
                                        owner.confirmation_last_error = str(exc)

                        await interaction.response.send_modal(HeroNameModal())

                    other.callback = choose_other
                    self.add_item(other)
                ignore = discord.ui.Button(label="不是敌方 / 忽略", style=discord.ButtonStyle.danger)

                async def ignore_event(interaction) -> None:
                    await self.resolve(interaction, "ignore", "", "忽略")

                ignore.callback = ignore_event
                self.add_item(ignore)

            async def claim(self, interaction, action: str, hero_id: str, hero_name: str) -> tuple[bool, str]:
                actor = str(getattr(interaction.user, "display_name", None) or interaction.user)
                acknowledgement = threading.Event()
                result: dict[str, Any] = {}
                owner._emit_confirmation({
                    "kind": "action", "id": review_id, "action": action,
                    "hero_id": hero_id, "hero_name": hero_name, "actor": actor,
                    "_ack_event": acknowledgement, "_ack_result": result,
                })
                # The Discord event loop must not touch Qt state directly. Wait
                # briefly for the GUI thread to atomically claim this pending
                # review so a simultaneous local click cannot be applied twice.
                await asyncio.to_thread(acknowledgement.wait, 2.0)
                if not result.get("accepted"):
                    text = "ℹ️ 这条确认已经在本地或另一端处理，没有重复应用。"
                elif action == "confirm":
                    text = f"✅ {actor} 已确认：{hero_name}—{spell}"
                else:
                    text = f"🚫 {actor} 已标记：不是敌方 / 忽略"
                return bool(result.get("accepted")), text

            async def resolve(self, interaction, action: str, hero_id: str, hero_name: str) -> None:
                _accepted, text = await self.claim(interaction, action, hero_id, hero_name)
                owner._disable_view(self)
                await interaction.response.edit_message(content=text, view=self)
                owner._confirmation_messages.pop(review_id, None)

            async def on_timeout(self) -> None:
                entry = owner._confirmation_messages.pop(review_id, None)
                if not entry:
                    return
                message, _view = entry
                owner._disable_view(self)
                try:
                    await message.edit(content="⌛ 这条 Discord 远程确认已超时；本地确认仍然可用。", view=self)
                except Exception:
                    pass

        view = ConfirmationView()
        evidence = payload.get("evidence_jpeg")
        kwargs: dict[str, Any] = {"embed": embed, "view": view}
        if isinstance(evidence, (bytes, bytearray)) and evidence:
            filename = f"spell-review-{review_id[:8]}.jpg"
            kwargs["file"] = discord.File(io.BytesIO(bytes(evidence)), filename=filename)
            embed.set_image(url=f"attachment://{filename}")
        message = await channel.send(**kwargs)
        self._confirmation_messages[review_id] = (message, view)
        self.confirmation_last_error = ""
        self._emit_confirmation({
            "kind": "posted", "id": review_id,
            "channel_id": str(getattr(channel, "id", self.confirmation_channel_id)),
        })

    async def _complete_confirmation(self, review_id: str, message_text: str) -> None:
        entry = self._confirmation_messages.pop(review_id, None)
        if not entry:
            return
        message, view = entry
        self._disable_view(view)
        try:
            await message.edit(content=message_text, view=view)
        except Exception as exc:
            self.confirmation_last_error = str(exc)

    async def _speak(self, text: str) -> None:
        if not self.voice_client or not self.voice_client.is_connected(): return
        import discord, edge_tts, imageio_ffmpeg
        folder = Path(tempfile.gettempdir()) / "wild_rift_timer_tts"; folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{uuid.uuid4().hex}.mp3"
        try:
            await edge_tts.Communicate(text, self.config.voice).save(str(path))
            while self.voice_client.is_playing(): await asyncio.sleep(.1)
            done = asyncio.Event(); source = discord.FFmpegPCMAudio(str(path), executable=imageio_ffmpeg.get_ffmpeg_exe())
            self.voice_client.play(source, after=lambda error: self.loop.call_soon_threadsafe(done.set)); await done.wait()
        except Exception as exc: self.last_error = str(exc)
        finally: path.unlink(missing_ok=True)
