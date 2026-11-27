let bridge = null;
let state = {};
let heroTarget = -1;
let reviewTargetId = "";
let spellTarget = null;
let editingProfileId = "";
let profileSignature = "";
let visibleScreenConfirmationId = "";
let visibleRosterConfirmationId = "";
let heroDialogMode = "";
const $ = id => document.getElementById(id);
const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));

function cmd(name, value = "") {
  if (!bridge) return;
  bridge.command(name, typeof value === "string" ? value : JSON.stringify(value));
}

new QWebChannel(qt.webChannelTransport, channel => {
  bridge = channel.objects.bridge;
  bridge.stateChanged.connect(render);
  bridge.getState(raw => {
    render(raw);
    requestAnimationFrame(resetHorizontalScroll);
  });
});

function resetHorizontalScroll() {
  document.documentElement.scrollLeft = 0;
  document.body.scrollLeft = 0;
}

$("side").onchange = event => {
  cmd("set_side", event.target.value);
  $("sideLabel").textContent = `Discord 自动计分板：敌方固定右侧；手动截图：${event.target.value === "left" ? "左侧" : "右侧"}`;
};
$("language").onchange = event => cmd("set_language", event.target.value);
$("profileQuick").onchange = event => cmd("profile_select", event.target.value);
$("dialogProfile").onchange = event => {
  editingProfileId = event.target.value;
  if (editingProfileId) cmd("profile_select", editingProfileId);
  fillConnection(editingProfileId);
};

function fmt(seconds) {
  const value = Math.max(0, Math.ceil(Number(seconds) || 0));
  return value ? `${Math.floor(value / 60)}:${String(value % 60).padStart(2, "0")}` : "就绪";
}

function spellCard(heroId, spell, slot) {
  if (!spell) return `<div class="spell empty" onclick="openSpell('${esc(heroId)}',${slot})">＋</div>`;
  return `<div class="spell ${spell.remaining_seconds > 0 ? "cooling" : ""}" onclick="openSpell('${esc(heroId)}',${slot})">
    ${spell.icon_url ? `<img src="${esc(spell.icon_url)}">` : ""}<span class="spell-name">${esc(spell.name)}</span>
    <b class="timer" data-ready="${Number(spell.ready_at_ms) || 0}">${fmt(spell.remaining_seconds)}</b></div>`;
}

function emptyRows() {
  return Array.from({length: 5}, (_, i) => `<article class="hero empty"><span class="hero-index">0${i + 1}</span><div class="avatar-placeholder"></div><div class="hero-copy"><h3>等待识别</h3><span class="source">尚无阵容信息</span></div><div></div>${spellCard("", null, 0)}${spellCard("", null, 1)}</article>`).join("");
}

function renderRosterRecognition() {
  const progress = state.roster_recognition || {};
  const box = $("rosterRecognition");
  const labels = {
    idle: "阵容识别尚未开始",
    waiting: "等待加载界面",
    running: "正在识别阵容",
    retrying: "这一帧没有可靠写入",
    partial: "阵容尚未完整",
    complete: "阵容识别完成",
    failed: "阵容识别未成功",
    manual_locked: "手动阵容已锁定"
  };
  const recognized = Number(progress.recognized || 0);
  const attempt = Number(progress.attempt || 0);
  const suffix = progress.source && progress.source !== "manual"
    ? ` · ${recognized}/5${attempt ? ` · 第 ${attempt} 次` : ""}`
    : recognized ? ` · ${recognized}/5` : "";
  box.className = `roster-recognition ${progress.status || "idle"}`;
  $("rosterRecognitionTitle").textContent = `${labels[progress.status] || "阵容识别状态"}${suffix}`;
  $("rosterRecognitionMessage").textContent = progress.message || "等待下一张可识别画面。";
  $("retryRosterBtn").disabled = !!state.busy || !progress.can_retry;
  $("retryRosterBtn").title = progress.can_retry
    ? "使用当前 Discord 直播帧重新识别；会解除手动阵容锁定"
    : "当前没有可重试的 Discord 直播画面";
}

function render(raw) {
  state = typeof raw === "string" ? JSON.parse(raw) : raw;
  const team = state.enemy_team || [];
  const reviews = state.pending_reviews || [];
  const stream = state.discord_stream || {};
  const stageModel = state.stage_model || {};
  document.body.classList.toggle("review-mode", reviews.length > 0);
  const knownCount = team.filter(member => member.hero && member.hero.id).length;
  $("count").textContent = `${knownCount} / 5`;
  const confidence = Number(state.screen_confidence || 0);
  const deviceLabel = stream.device_label
    ? ` · ${stream.device_label}${stream.content_resolution ? ` ${stream.content_resolution}` : ""}${stream.coordinate_label ? ` · ${stream.coordinate_label}` : ""}`
    : "";
  $("screen").textContent = `当前画面：${state.screen_label || "尚未检测"}${state.screen_type !== "unknown" && confidence ? ` ${Math.round(confidence * 100)}%` : ""}${deviceLabel}`;
  $("monitorStatus").textContent = state.monitor_status || "实时监控：尚未选择范围";
  $("monitorChip").textContent = state.monitoring ? "● 技能监控中" : state.busy ? "● 阵容识别中" : stream.running ? "● 自动检测中" : "● 就绪";
  $("monitorChip").className = state.monitoring || state.busy || stream.running ? "ok" : "tag";
  $("lastText").textContent = state.last_text || "英雄未识别时，此区域会切换为确认面板。";
  $("ocr").textContent = state.ocr_text || "暂无 OCR 记录";
  $("log").textContent = state.ocr_log || "";
  $("pending").textContent = `待确认 ${reviews.length}`;
  $("addHeroBtn").disabled = !state.can_add_hero;
  $("addHeroBtn").title = state.can_add_hero ? "手动添加敌方英雄" : "截图阵容已固定或当前已有五名英雄";
  $("forceLoadingBtn").disabled = !!state.busy || !stream.running || !stream.has_current_frame;
  $("forceLoadingBtn").title = stream.has_current_frame
    ? "跳过自动画面类型判断，直接用当前完整 Discord 直播帧识别加载阵容"
    : "请先连接 Discord 直播并等待画面预览出现";
  $("notice").textContent = state.notice || "阵容尚未载入。请从加载界面或游戏计分板识别。";
  $("language").value = state.language || "zh-Hans";
  $("side").value = state.scoreboard_side || "right";
  $("sideLabel").textContent = `Discord 自动计分板：敌方固定右侧；手动截图：${state.scoreboard_side === "left" ? "左侧" : "右侧"}`;
  renderRosterRecognition();
  renderConnectionSelectors(stream);
  const profile = (stream.profiles || []).find(item => item.id === stream.selected_profile_id);
  const sourceLabel = stream.capture_source === "window_capture" ? "窗口抓取" : stream.capture_source === "screen_capture" ? "桌面抓取" : "等待画面";
  const voice = state.voice || {};
  const voiceLabel = voice.enabled ? `Discord 语音：${voice.status || "未连接"}` : voice.local_enabled ? "本地语音播报已启用" : "语音播报：关";
  const viewportLabel = stream.viewport_mode === "focus" ? "Discord 扩张画面" : stream.viewport_mode === "embedded" ? "Discord 页面内画面" : "等待画面尺寸";
  const geometryLabel = stream.content_resolution
    ? `${stream.content_resolution} · ${Number(stream.device_aspect || 0).toFixed(2)}:1 · ${stream.coordinate_label || stream.device_label || "自动坐标"}`
    : "正在识别直播内容尺寸";
  const modelLabel = stageModel.available
    ? `画面模型 ${stageModel.model_version || "已启用"} · ${stageModel.label || "unknown"} ${Math.round(Number(stageModel.confidence || 0) * 100)}%${stageModel.vetoed_loading ? " · 已否决加载误判" : ""}${stageModel.inbox_count ? ` · 待审核 ${stageModel.inbox_count}` : ""}`
    : "画面模型未启用，使用规则回退";
  $("streamDetail").textContent = `${profile ? `配置：${profile.name} · ` : ""}${sourceLabel}${stream.window_title ? ` · ${stream.window_title}` : ""} · ${viewportLabel} · ${geometryLabel}${stream.manual_override ? " · 当前使用手动范围" : " · 尺寸变化时自动重新标定"} · ${voiceLabel} · ${modelLabel}`;
  const previewUrl = state.preview_image || "";
  const previewNode = $("preview");
  const previewFrame = previewNode.parentElement;
  previewFrame.classList.toggle("empty-preview", !previewUrl);
  previewNode.style.display = previewUrl ? "block" : "none";
  if (previewUrl) previewNode.src = previewUrl;
  else previewNode.removeAttribute("src");
  $("roster").innerHTML = team.length ? team.map((member, index) => {
    const hero = member.hero || {};
    const portrait = hero.icon_url
      ? `<img class="hero-avatar" src="${esc(hero.icon_url)}">`
      : `<div class="avatar-placeholder"></div>`;
    return `<article class="hero ${hero.id ? "" : "needs-correction"}"><span class="hero-index">0${index + 1}</span>${portrait}
      <div class="hero-copy"><h3>${esc(hero.name || "待识别")}</h3><span class="source">${esc(hero.source || "等待识别")}${hero.confidence ? ` · ${Math.round(hero.confidence * 100)}%` : ""}</span></div>
      <button class="modify" onclick="openHero(${index})">${hero.id ? "纠正阵容" : "选择英雄"}</button>
      ${spellCard(hero.id || "", (member.spells || [])[0], 0)}${spellCard(hero.id || "", (member.spells || [])[1], 1)}</article>`;
  }).join("") : emptyRows();
  renderReview();
  renderScreenConfirmation();
  renderRosterConfirmation();
  updateVoiceStatus();
  if (window.scrollX) resetHorizontalScroll();
}

function renderScreenConfirmation() {
  const confirmation = state.screen_confirmation || null;
  const dialog = $("screenConfirmDialog");
  if (!confirmation) {
    visibleScreenConfirmationId = "";
    if (dialog.open) dialog.close();
    return;
  }
  $("screenConfirmMessage").textContent = confirmation.message || "程序检测到疑似加载界面。";
  const confidenceText = `画面判断 ${Math.round(Number(confirmation.confidence || 0) * 100)}%`;
  const recognitionText = confirmation.recognized == null
    ? "尚未开始阵容识别"
    : `快速阵容识别 ${Number(confirmation.recognized || 0)}/5`;
  $("screenConfirmDetail").textContent = `${confidenceText} · ${recognitionText} · 请按直播方视角选择敌方所在排`;
  if (visibleScreenConfirmationId === confirmation.id || dialog.open) return;
  if ([...document.querySelectorAll("dialog[open]")].some(item => item !== dialog)) return;
  visibleScreenConfirmationId = confirmation.id;
  dialog.showModal();
}

function answerScreenConfirmation(action) {
  const confirmation = state.screen_confirmation || {};
  if (!confirmation.id) return;
  closeDialog("screenConfirmDialog");
  cmd("screen_confirmation", {id: confirmation.id, action});
}

function setHeroEvidence(src = "") {
  const evidence = $("heroEvidence");
  evidence.style.display = src ? "block" : "none";
  if (src) evidence.src = src;
  else evidence.removeAttribute("src");
}

function renderRosterConfirmation() {
  const confirmation = state.roster_confirmation || null;
  const dialog = $("heroDialog");
  if (!confirmation) {
    visibleRosterConfirmationId = "";
    if (heroDialogMode === "roster_completion" && dialog.open) dialog.close();
    if (heroDialogMode === "roster_completion") heroDialogMode = "";
    return;
  }
  if (state.screen_confirmation || $("screenConfirmDialog").open) return;
  if (visibleRosterConfirmationId === confirmation.id) return;
  if (dialog.open && heroDialogMode !== "roster_completion") return;
  if ([...document.querySelectorAll("dialog[open]")].some(item => item !== dialog)) return;
  // A clearer background frame can fill the slot that this dialog was showing.
  // Replace the open picker with the new first-missing slot instead of leaving
  // a stale dialog that would overwrite an already recognized hero.
  if (dialog.open) dialog.close();
  visibleRosterConfirmationId = confirmation.id;
  heroDialogMode = "roster_completion";
  reviewTargetId = "";
  heroTarget = Number(confirmation.active_slot || 0);
  $("heroTitle").textContent = `补全第 ${heroTarget + 1} 位敌方英雄`;
  $("heroContext").textContent = confirmation.message || "请选择当前阵容中没有识别出来的英雄。";
  $("heroEditActions").style.display = "none";
  setHeroEvidence(confirmation.evidence_image || "");
  $("heroSearch").value = "";
  renderHeroes();
  dialog.showModal();
}

function openHero(index) {
  if (index < 0 && !state.can_add_hero) return;
  heroDialogMode = "manual";
  reviewTargetId = "";
  heroTarget = index;
  const member = index >= 0 ? (state.enemy_team || [])[index] : null;
  const current = member && member.hero ? member.hero : null;
  $("heroTitle").textContent = index < 0 ? "手动添加英雄" : `纠正第 ${index + 1} 位英雄`;
  $("heroContext").textContent = index < 0
    ? "从完整英雄列表中添加一名敌方英雄。"
    : `当前结果：${current && current.id ? current.name : "待修正"}。选择正确英雄后会立即保存并锁定，本局自动识别不会再覆盖。`;
  $("heroEditActions").style.display = index >= 0 && current && current.id ? "flex" : "none";
  setHeroEvidence("");
  $("heroSearch").value = "";
  renderHeroes();
  $("heroDialog").showModal();
}

function openReviewHero(reviewId) {
  heroDialogMode = "review";
  reviewTargetId = reviewId;
  heroTarget = -1;
  $("heroTitle").textContent = "指定这条提示对应的英雄";
  $("heroContext").textContent = "选择这条技能提示所属的敌方英雄；这不会关闭本地识别功能。";
  $("heroEditActions").style.display = "none";
  setHeroEvidence("");
  $("heroSearch").value = "";
  renderHeroes();
  $("heroDialog").showModal();
}

function renderHeroes() {
  const needle = $("heroSearch").value.trim().toLowerCase();
  const currentId = heroTarget >= 0 && (state.enemy_team || [])[heroTarget]
    ? (((state.enemy_team || [])[heroTarget].hero || {}).id || "")
    : "";
  const occupied = new Set((state.enemy_team || []).map(member => (member.hero || {}).id).filter(Boolean));
  const heroes = (state.heroes || []).filter(hero =>
    (!needle || hero.name.toLowerCase().includes(needle) || hero.id.toLowerCase().includes(needle)) &&
    (reviewTargetId || !occupied.has(hero.id) || hero.id === currentId)
  );
  $("heroGrid").innerHTML = heroes.map(hero => {
    const isCurrent = hero.id === currentId;
    return `<button class="hero-choice ${isCurrent ? "current" : ""}" ${isCurrent ? "disabled" : ""} onclick="chooseHero('${esc(hero.id)}')"><img src="${esc(hero.icon_url)}"><span>${esc(hero.name)}${isCurrent ? "（当前）" : ""}</span></button>`;
  }).join("");
}

function chooseHero(id) {
  if (reviewTargetId) {
    cmd("review", {id: reviewTargetId, action: "confirm", hero_id: id});
    reviewTargetId = "";
  } else if (heroTarget < 0) cmd("add_hero", id);
  else cmd("replace_hero", {index: heroTarget, hero_id: id});
  closeDialog("heroDialog");
}

function removeCurrentHero() {
  if (heroTarget < 0) return;
  cmd("remove_hero", heroTarget);
  closeDialog("heroDialog");
}

function openSpell(heroId, slot) {
  if (!heroId) return;
  spellTarget = {heroId, slot};
  const member = (state.enemy_team || []).find(item => item.hero && item.hero.id === heroId);
  const current = member && (member.spells || [])[slot];
  $("currentSpell").innerHTML = current ? `<div class="modal-actions"><b>当前：${esc(current.name)}</b><button onclick="spellAction('restart')">从现在重新计时</button><button onclick="spellAction('ready')">设为就绪</button><button onclick="spellAction('clear')">清除此槽</button></div>` : `<p>当前技能槽为空，请选择技能。</p>`;
  $("spellGrid").innerHTML = (state.spell_catalog || []).map(spell => `<button class="spell-choice" onclick="assignSpell('${esc(spell.name)}')">${esc(spell.name)}</button>`).join("");
  $("spellDialog").showModal();
}

function assignSpell(spell) {
  cmd("spell", {hero_id: spellTarget.heroId, slot: spellTarget.slot, action: "assign", spell});
  closeDialog("spellDialog");
}
function spellAction(action) {
  cmd("spell", {hero_id: spellTarget.heroId, slot: spellTarget.slot, action});
  closeDialog("spellDialog");
}

function renderReview() {
  const review = (state.pending_reviews || [])[0];
  if (!review) { $("reviewBox").innerHTML = ""; return; }
  const candidates = review.candidates || [];
  const suggested = review.suggested;
  const suggestedButton = suggested ? `<div class="review-suggestion"><span>低置信度候选（不会自动计时）：</span><button class="candidate" onclick="reviewAction('${review.id}','confirm','${esc(suggested.id)}')"><img src="${esc(suggested.icon_url)}"><span>疑似 ${esc(suggested.name)} · ${Math.round((suggested.confidence || 0) * 100)}%</span></button></div>` : "";
  const candidateButtons = candidates.filter(hero => !suggested || hero.id !== suggested.id).map(hero => `<button class="candidate" onclick="reviewAction('${review.id}','confirm','${esc(hero.id)}')"><img src="${esc(hero.icon_url)}"><span>${esc(hero.name)}</span></button>`).join("");
  const rosterHint = candidates.length
    ? `优先从当前已确认的 ${candidates.length} 名敌方英雄中选择。`
    : "当前敌方阵容还没有恢复，无法生成五人快捷候选。";
  const discordStatus = {
    sent: "Discord 确认卡已发送；本地仍可同时处理。",
    sending: "正在发送 Discord 确认卡；本地仍可立即处理。",
    waiting: "Discord Bot 尚未就绪，稍后会自动重试；请先在本地处理也可以。",
    failed: `Discord 确认卡发送失败：${review.discord_error || "未知错误"}；本地确认不受影响。`,
    disabled: "Discord 远程确认未启用；当前使用本地确认。"
  }[review.discord_delivery] || "本地确认可用。";
  $("reviewBox").innerHTML = `<div class="review"><h2>当前队列第 ${review.queue_index} 条｜共 ${review.queue_total} 条｜${esc(review.spell)}</h2>
    <p>技能置信度 ${Math.round(review.confidence * 100)}% · 来源 ${esc(review.source)}</p>
    <p>${rosterHint}</p>
    <p>${esc(discordStatus)}</p>
    <p class="review-warning">检测时间已记录：检测后已过 ${review.elapsed} 秒；确认英雄后会从原检测时刻计算，约剩 ${review.remaining} 秒。</p>
    ${review.evidence_image ? `<img class="review-image" src="${esc(review.evidence_image)}" onclick="showImage(this.src)">` : ""}
    <p>OCR：${esc(review.ocr_text)}</p>
    ${suggestedButton}
    ${candidateButtons ? `<div class="candidate-row">${candidateButtons}</div>` : (suggested ? "" : `<div class="review-empty">没有快捷候选。请打开完整英雄列表，按中文名或英文名搜索后直接确认。</div>`)}
    ${candidates.length < 5 ? `<div class="review-select-row"><button class="primary" onclick="openReviewHero('${review.id}')">从完整英雄列表选择</button><span>支持中文名和英文名搜索</span></div>` : ""}
    <div class="review-actions"><button onclick="reviewAction('${review.id}','ignore')">不是敌方 / 忽略</button><button onclick="reviewAction('${review.id}','later')">稍后处理</button><button onclick="showImage('${esc(review.evidence_image)}')">查看完整证据图与 OCR 原文</button></div></div>`;
}

function reviewAction(id, action, heroId = "") { cmd("review", {id, action, hero_id: heroId}); }

function renderConnectionSelectors(stream) {
  const profiles = stream.profiles || [];
  const selected = stream.selected_profile_id || "";
  const signature = JSON.stringify([selected, profiles.map(profile => [profile.id, profile.name])]);
  if (signature === profileSignature) return;
  profileSignature = signature;
  const options = profiles.map(profile => `<option value="${esc(profile.id)}">${esc(profile.name)}</option>`).join("");
  $("profileQuick").innerHTML = profiles.length ? options : `<option value="">未保存频道</option>`;
  $("profileQuick").value = selected;
  const dialogValue = editingProfileId || selected;
  $("dialogProfile").innerHTML = `<option value="">新配置（尚未保存）</option>${options}`;
  $("dialogProfile").value = profiles.some(profile => profile.id === dialogValue) ? dialogValue : "";
}

function selectedProfile(id = null) {
  const stream = state.discord_stream || {};
  const target = id === null ? (stream.selected_profile_id || "") : id;
  return (stream.profiles || []).find(profile => profile.id === target) || null;
}

function fillConnection(id = "") {
  const profile = id ? selectedProfile(id) : null;
  $("profileName").value = profile ? profile.name || "" : "";
  $("guildId").value = profile ? profile.guild_id || "" : "";
  $("channelId").value = profile ? profile.channel_id || profile.voice_channel_id || profile.stream_channel_id || "" : (state.voice || {}).voice_channel_id || "";
  $("confirmChannelId").value = profile ? profile.confirmation_channel_id || "" : "";
  $("titleHint").value = profile ? profile.title_hint || "" : "";
}

function openVoice() {
  const voice = state.voice || {};
  const stream = state.discord_stream || {};
  editingProfileId = stream.selected_profile_id || "";
  profileSignature = "";
  renderConnectionSelectors(stream);
  fillConnection(editingProfileId);
  $("localVoice").checked = !!voice.local_enabled;
  $("discordVoice").checked = !!voice.enabled;
  $("remoteConfirm").checked = voice.confirmations_enabled !== false;
  $("botToken").value = "";
  $("voiceName").value = voice.voice || "zh-CN-XiaoxiaoNeural";
  updateVoiceStatus();
  $("voiceDialog").showModal();
}

function newConnection() {
  editingProfileId = "";
  $("dialogProfile").value = "";
  fillConnection("");
  $("profileName").focus();
}

function saveConnection() {
  const channelId = $("channelId").value;
  cmd("profile_save", {
    id: editingProfileId,
    name: $("profileName").value,
    guild_id: $("guildId").value,
    channel_id: channelId,
    stream_channel_id: channelId,
    voice_channel_id: channelId,
    confirmation_channel_id: $("confirmChannelId").value,
    title_hint: $("titleHint").value
  });
  cmd("voice_save", {local_enabled: $("localVoice").checked, enabled: $("discordVoice").checked, confirmations_enabled: $("remoteConfirm").checked, bot_token: $("botToken").value, voice_channel_id: channelId, voice: $("voiceName").value});
  closeDialog("voiceDialog");
}

function deleteConnection() {
  if (!editingProfileId) return;
  const profile = selectedProfile(editingProfileId);
  if (!confirm(`删除频道配置“${profile ? profile.name : editingProfileId}”？`)) return;
  cmd("profile_delete", editingProfileId);
  editingProfileId = "";
  closeDialog("voiceDialog");
}
function updateVoiceStatus() {
  const voice = state.voice || {};
  const remote = voice.confirmations_enabled ? `远程确认：${voice.confirmation_status || "等待连接"}` : "远程确认：关";
  $("voiceStatus").textContent = `Discord：${voice.status || "未连接"} · ${remote}${voice.has_token ? " · Token 已保存" : " · 尚未设置 Token"}${voice.error ? ` · ${voice.error}` : ""}`;
}

function closeDialog(id) {
  const dialog = $(id);
  if (dialog.open) dialog.close();
  if (id === "heroDialog") heroDialogMode = "";
}
function showImage(src) { if (!src) return; $("largeImage").src = src; $("imageDialog").showModal(); }
function zoomPreview() { showImage($("preview").src); }

setInterval(() => document.querySelectorAll(".timer[data-ready]").forEach(node => {
  const ready = Number(node.dataset.ready);
  if (ready) node.textContent = fmt((ready - Date.now()) / 1000);
}), 250);
