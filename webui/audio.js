/* ChuX Studio · GPT-SoVITS 语音工坊
   GPT-SoVITS v2 zero-shot cloning, VoxCPM2 cloning and RVC timbre conversion. */
(() => {
  "use strict";

  const el = key => byId("audio" + key);
  const api = "/api/audio/";
  const ui = {
    data: null, selectedRefs: new Set(), knownRefs: new Set(),
    refsSig: "", sourceSig: "", voicesSig: "", outputsSig: "",
    voiceId: "", sourceId: "", activeOutput: "", outputShown: "",
    lastVoiceId: "", lastHasIndex: null,
    uploading: 0, fetching: false, firstStatus: true,
    activeMode: "tts", engineDrawerTouched: false,
    filesRefsSig: "", filesVoicesSig: "", filesOutputsSig: "",
  };

  const fmtDuration = value => {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return "时长未知";
    const seconds = Math.max(0, Number(value));
    if (seconds < 60) return seconds.toFixed(seconds < 10 ? 1 : 0) + " 秒";
    const m = Math.floor(Math.round(seconds) / 60), s = Math.round(seconds) % 60;
    return m + " 分 " + s + " 秒";
  };
  const fmtSpeed = bps => {
    const n = Number(bps);
    if (!Number.isFinite(n) || n <= 0) return "0 B/s";
    return formatBytes(n) + "/s";
  };
  const fmtEta = seconds => {
    const s = Math.round(Number(seconds));
    if (!Number.isFinite(s) || s < 0) return "";
    if (s < 60) return s + " 秒";
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const rem = s % 60;
    if (h > 0) return h + " 小时 " + m + " 分";
    return m + " 分 " + String(rem).padStart(2, "0") + " 秒";
  };
  const fmtTime = stamp => {
    if (!stamp) return "";
    try {
      return new Date(Number(stamp) * 1000).toLocaleString("zh-CN", {
        month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
      });
    } catch { return ""; }
  };
  const stateRunning = () => ["running", "stopping"].includes(ui.data?.state);
  const isBusy = () => !!ui.data?.busy || ui.uploading > 0 || ui.fetching;
  const currentEngine = () => {
    const value = el("Engine").value;
    return value === "voxcpm" || value === "qwen" ? value : "sovits";
  };
  const engineLabel = item => {
    if (item.kind === "vc") return "RVC 音色转换";
    if (item.engine === "sovits") return "GPT-SoVITS 克隆语音";
    if (item.engine === "qwen") return "Qwen3-TTS 克隆语音";
    return "VoxCPM2 克隆语音";
  };
  const engineShort = item => {
    if (item.kind === "vc") return "RVC 音色转换";
    if (item.engine === "sovits") return "GPT-SoVITS 克隆";
    if (item.engine === "qwen") return "Qwen3-TTS 克隆";
    return "VoxCPM2 克隆";
  };
  const orderedSelected = () => {
    const byId = new Map((ui.data?.refs || []).map(ref => [ref.id, ref]));
    return Array.from(ui.selectedRefs, id => byId.get(id)).filter(Boolean);
  };
  const selectedInstallEngines = () => {
    const box = el("InstallSelect");
    if (!box) return ["sovits", "qwen", "voxcpm", "rvc"];
    return Array.from(box.querySelectorAll('input[name="audioInstallEngine"]:checked'), input => input.value);
  };
  const syncInstallButton = () => {
    const installing = stateRunning() && ui.data?.mode === "install";
    const installButton = el("InstallBtn");
    const chosen = selectedInstallEngines();
    installButton.disabled = isBusy() || stateRunning() || (!installing && chosen.length === 0);
    installButton.textContent = installing
      ? "正在安装语音引擎…"
      : chosen.length
        ? "安装所选引擎（" + chosen.length + " 项）"
        : "请先勾选要安装的引擎";
  };

  async function json(url, options = {}) {
    const timeout = options.timeout || 60000;
    const response = await fetch(url, {
      cache: "no-store", ...options, signal: AbortSignal.timeout(timeout),
    });
    let data = {};
    try { data = await response.json(); } catch {}
    if (!response.ok) {
      const detail = data && data.detail;
      throw new Error(typeof detail === "string" ? detail : "请求失败（" + response.status + "）");
    }
    return data;
  }

  function uploadFile(url, file, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", url, true);
      xhr.timeout = 30 * 60 * 1000;
      xhr.setRequestHeader("Content-Type", file.type || "application/octet-stream");
      xhr.upload.onprogress = event => {
        if (event.lengthComputable && onProgress) onProgress(event.loaded, event.total);
      };
      xhr.onload = () => {
        let data = {};
        try { data = JSON.parse(xhr.responseText || "{}"); } catch {}
        if (xhr.status >= 200 && xhr.status < 300) resolve(data);
        else reject(new Error(typeof data.detail === "string" ? data.detail : "上传失败（" + xhr.status + "）"));
      };
      xhr.onerror = () => reject(new Error("上传中断，请检查网络后重试"));
      xhr.onabort = () => reject(new Error("上传已取消，请重试"));
      xhr.ontimeout = () => reject(new Error("上传超时，请重试"));
      xhr.send(file);
    });
  }

  function renderRuntime(runtime) {
    const chips = [];
    const add = (label, ok, detail, optional) => {
      const chip = document.createElement("span");
      chip.className = "audio-chip " + (ok ? "ok" : optional ? "" : "missing");
      chip.textContent = label + (ok ? " ✓" : optional ? " · 按需下载" : " · 待安装");
      chip.title = detail || "";
      chips.push(chip);
    };
    add("GPT-SoVITS 运行环境", runtime.sovits_runtime);
    add("GPT-SoVITS 模型资源", runtime.sovits_assets);
    add("Qwen3-TTS 运行环境", runtime.qwen_runtime);
    add("Qwen3-TTS 0.6B 模型", runtime.qwen_models?.["0.6B"]);
    add("Qwen3-TTS 1.7B 模型", runtime.qwen_models?.["1.7B"], "选用 1.7B 时自动下载，不选可不装", true);
    add("VoxCPM2 运行环境", runtime.tts_runtime);
    add("VoxCPM2 模型", runtime.tts_model);
    add("RVC 运行环境", runtime.rvc_runtime);
    add("RVC 推理资源", runtime.rvc_assets);
    add("FFmpeg", runtime.ffmpeg);
    el("RuntimeChips").replaceChildren(...chips);

    const sovitsReady = runtime.sovits_ready;
    const qwenReady = runtime.qwen_ready;
    const allReady = !!runtime.all_ready || !!(runtime.tts_ready && runtime.rvc_ready && runtime.tts_model && sovitsReady && qwenReady);
    const partial = !!(runtime.sovits_runtime || runtime.qwen_runtime || runtime.tts_ready || runtime.rvc_ready || runtime.sovits_assets);
    const badge = el("EngineBadge");
    badge.textContent = allReady ? "已就绪" : partial ? "部分就绪" : "未安装";
    badge.className = "badge " + (allReady ? "ok" : partial ? "warn" : "");
    const readyMap = {
      sovits: !!(runtime.sovits_runtime && runtime.sovits_assets),
      qwen: !!(runtime.qwen_runtime && runtime.qwen_models?.["0.6B"]),
      voxcpm: !!(runtime.tts_ready && runtime.tts_model),
      rvc: !!runtime.rvc_ready,
    };
    const readyCount = Object.values(readyMap).filter(Boolean).length;
    const installing = stateRunning() && ui.data?.mode === "install";
    const engineDot = el("EngineDot");
    const engineSummary = el("EngineSummary");
    if (engineDot) {
      engineDot.dataset.tone = installing ? "running" : allReady ? "ok" : readyCount > 0 ? "warn" : "";
    }
    if (engineSummary) {
      engineSummary.textContent = installing
        ? "正在安装引擎…"
        : allReady
          ? "引擎管理 · 4/4 就绪"
          : readyCount > 0
            ? "引擎管理 · " + readyCount + "/4 就绪"
            : "引擎未安装 · 点击配置";
    }
    const drawer = el("EngineCard");
    const toggle = el("EngineToggle");
    if (drawer && toggle && !ui.engineDrawerTouched) {
      const shouldOpen = readyCount === 0 && !installing;
      drawer.hidden = !shouldOpen;
      toggle.setAttribute("aria-expanded", String(shouldOpen));
    }
    const installSelect = el("InstallSelect");
    if (installSelect) {
      installSelect.hidden = false;
      for (const input of installSelect.querySelectorAll('input[name="audioInstallEngine"]')) {
        const done = !!readyMap[input.value];
        if (!input.dataset.userTouched && done) input.checked = false;
        input.disabled = installing;
        const pill = installSelect.querySelector('[data-engine-pill="' + input.value + '"]');
        if (pill) {
          pill.textContent = done ? "已就绪" : "待安装";
          pill.classList.toggle("ok", done);
        }
      }
    }
    const installButton = el("InstallBtn");
    installButton.hidden = allReady && !installing;
    if (el("RefDeleteSel")) el("RefDeleteSel").disabled = isBusy() || orderedSelected().length === 0;
    syncInstallButton();
    let hint;
    if (installing) hint = "安装进行中，可在右侧查看进度与运行日志。";
    else if (allReady) hint = "语音引擎已就绪。GPT-SoVITS、Qwen3-TTS、VoxCPM2 文字克隆与 RVC 音色转换均可使用；Qwen3-TTS 1.7B 首次选用时自动下载。";
    else if (sovitsReady || qwenReady) hint = "已有可用的克隆引擎，可以直接开始合成；其余引擎可按需点击「安装 / 补全语音引擎」补齐。";
    else if (runtime.sovits_runtime || runtime.qwen_runtime || runtime.tts_runtime || runtime.rvc_runtime) hint = runtime.ffmpeg ? "运行环境已安装，仍有模型或推理资源待补全。首次克隆 GPT-SoVITS 或选用 Qwen3-TTS 1.7B 时也会自动补全对应模型。" : "缺少 ffmpeg，请点击安装 / 补全语音引擎。";
    else hint = "首次使用需安装独立运行环境并下载 GPT-SoVITS（约 1.8 GB）、Qwen3-TTS 0.6B（约 2.5 GB）、VoxCPM2 与 RVC 资源，建议预留 45 GB 磁盘空间与 NVIDIA 显卡。";
    el("RuntimeHint").textContent = hint;
  }

  function syncRefBulkBar() {
    const refs = ui.data?.refs || [];
    const bar = el("RefBulk");
    if (!bar) return;
    bar.hidden = refs.length === 0;
    const count = orderedSelected().length;
    if (el("RefBulkInfo")) el("RefBulkInfo").textContent = "已选 " + count + " / " + refs.length + " 段";
    if (el("RefSelectAll")) el("RefSelectAll").disabled = count === refs.length;
    if (el("RefSelectNone")) el("RefSelectNone").disabled = count === 0;
    if (el("RefDeleteSel")) {
      el("RefDeleteSel").disabled = isBusy() || count === 0;
      el("RefDeleteSel").textContent = count ? "删除已选（" + count + "）" : "删除已选";
    }
  }

  function updateTtsHint() {
    syncRefBulkBar();
    const refs = ui.data?.refs || [];
    const chosen = orderedSelected();
    let text;
    if (!refs.length) text = "还没有参考音频，请先在上方上传。";
    else if (!chosen.length) text = "请至少勾选一段参考音频用于克隆。";
    else if (currentEngine() === "sovits" || currentEngine() === "qwen") {
      const first = chosen[0];
      const engineName = currentEngine() === "qwen" ? "Qwen3-TTS" : "GPT-SoVITS";
      text = engineName + " 将只使用勾选的第 1 段「" + first.name + "」(" + fmtDuration(first.duration) + ") 作为参考" +
        (chosen.length > 1 ? "，其余 " + (chosen.length - 1) + " 段不会参与本次克隆。" : "。") +
        "建议 3–10 秒清晰人声。";
    }
    else {
      const known = chosen.every(ref => Number.isFinite(Number(ref.duration)) && ref.duration !== null);
      const total = chosen.reduce((sum, ref) => sum + (Number(ref.duration) || 0), 0);
      text = "已选 " + chosen.length + " 段参考音频" + (known ? " · 合计 " + fmtDuration(total) : "") +
        " · 克隆时按顺序使用，最多取前 45 秒。";
    }
    el("TtsRefsHint").textContent = text;
    const trainHint = el("TrainRefsHint");
    if (trainHint) {
      if (!refs.length) trainHint.textContent = "还没有参考音频，请先在上方上传并勾选要用于训练的干声片段。";
      else if (!chosen.length) trainHint.textContent = "请至少勾选 1 段上方参考音频作为音色训练素材。";
      else {
        const known = chosen.every(ref => Number.isFinite(Number(ref.duration)) && ref.duration !== null);
        const total = chosen.reduce((sum, ref) => sum + (Number(ref.duration) || 0), 0);
        trainHint.textContent = "已选 " + chosen.length + " 段训练素材" + (known ? " · 总时长 " + fmtDuration(total) : "") +
          " · 训练完成后将自动加入 RVC 音色库。";
      }
    }
  }

  function renderRefs(refs) {
    const ids = new Set(refs.map(ref => ref.id));
    for (const id of Array.from(ui.selectedRefs)) if (!ids.has(id)) ui.selectedRefs.delete(id);
    for (const id of ids) if (!ui.knownRefs.has(id)) ui.selectedRefs.add(id);
    ui.knownRefs = ids;
    const refsCountBadge = el("RefsCountBadge");
    if (refsCountBadge) {
      const maxRefs = ui.data?.limits?.max_refs || 8;
      refsCountBadge.textContent = refs.length + " / " + maxRefs + " 段";
    }
    const signature = JSON.stringify(refs.map(ref => [ref.id, ref.name, ref.duration, ref.size]));
    if (signature !== ui.refsSig) {
      ui.refsSig = signature;
      if (!refs.length) {
        const none = document.createElement("p");
        none.className = "audio-none";
        none.textContent = "还没有参考音频。上传 1–8 段清晰人声即可用于克隆、转换或音色训练。";
        el("RefList").replaceChildren(none);
      } else {
        el("RefList").replaceChildren(...refs.map((ref, index) => {
          const row = document.createElement("div");
          row.className = "audio-ref-item" + (ui.selectedRefs.has(ref.id) ? " selected" : "");
          row.dataset.id = ref.id;

          const top = document.createElement("div");
          top.className = "audio-ref-top";

          const check = document.createElement("label");
          check.className = "audio-ref-check";
          const box = document.createElement("input");
          box.type = "checkbox";
          box.checked = ui.selectedRefs.has(ref.id);
          box.setAttribute("aria-label", "使用参考音频 " + ref.name);
          box.onchange = () => {
            if (box.checked) ui.selectedRefs.add(ref.id); else ui.selectedRefs.delete(ref.id);
            row.classList.toggle("selected", box.checked);
            updateTtsHint();
            updateButtons();
          };
          const number = document.createElement("span");
          number.className = "audio-ref-index";
          number.textContent = String(index + 1).padStart(2, "0");
          check.append(box, number);

          const info = document.createElement("div");
          info.className = "audio-ref-info";
          const name = document.createElement("b");
          name.textContent = ref.name;
          name.title = ref.name;
          const meta = document.createElement("small");
          meta.textContent = fmtDuration(ref.duration) + " · " + formatBytes(ref.size);
          info.append(name, meta);

          const rename = document.createElement("button");
          rename.type = "button";
          rename.className = "plain";
          rename.textContent = "重命名";
          rename.title = "重命名 " + ref.name;
          rename.onclick = () => renameRef(ref);

          const remove = document.createElement("button");
          remove.type = "button";
          remove.className = "plain audio-ref-del";
          remove.textContent = "移除";
          remove.title = "移除 " + ref.name;
          remove.onclick = () => deleteRef(ref);

          top.append(check, info, rename, remove);

          const player = document.createElement("audio");
          player.controls = true;
          player.preload = "none";
          player.src = ref.url;

          row.append(top, player);
          return row;
        }));
      }
    }
    // Keep existing checkbox states in sync after re-renders.
    for (const row of el("RefList").querySelectorAll(".audio-ref-item")) {
      const on = ui.selectedRefs.has(row.dataset.id);
      const box = row.querySelector("input[type=checkbox]");
      if (box) box.checked = on;
      row.classList.toggle("selected", on);
    }
    updateTtsHint();

    const signatureSource = JSON.stringify(refs.map(ref => [ref.id, ref.name]));
    const select = el("VcSource");
    if (signatureSource !== ui.sourceSig) {
      ui.sourceSig = signatureSource;
      const previous = ui.sourceId || select.value;
      select.replaceChildren();
      const placeholder = document.createElement("option");
      placeholder.value = "";
      placeholder.textContent = refs.length ? "选择一段原声音频" : "先上传参考音频";
      select.append(placeholder);
      for (const ref of refs) {
        const option = document.createElement("option");
        option.value = ref.id;
        option.textContent = ref.name + " · " + fmtDuration(ref.duration);
        select.append(option);
      }
      if (ids.has(previous)) ui.sourceId = previous;
      else ui.sourceId = refs.length ? refs[refs.length - 1].id : "";
      select.value = ui.sourceId;
    }
    updateTtsHint();
  }

  function updateVoiceMeta() {
    const voices = ui.data?.voices || [];
    const voice = voices.find(item => item.id === ui.voiceId);
    const rate = el("IndexRate");
    if (!voice) {
      el("VoiceMeta").textContent = voices.length
        ? "请选择一个目标音色；未选音色时无法转换。"
        : "还没有上传 RVC 音色，请在下方音色库上传自己训练好的 .pth 模型。";
      rate.disabled = true;
      rate.value = "0";
      ui.lastVoiceId = "";
      ui.lastHasIndex = null;
      return;
    }
    rate.disabled = !voice.has_index;
    if (ui.lastVoiceId !== voice.id || ui.lastHasIndex !== voice.has_index) {
      rate.value = voice.has_index ? "0.75" : "0";
    }
    ui.lastVoiceId = voice.id;
    ui.lastHasIndex = voice.has_index;
    el("VoiceMeta").textContent = voice.name + " · " + formatBytes(voice.size) + " · " +
      (voice.has_index ? "已配检索索引 " + voice.index_name : "未配 .index，检索融合度按 0 运行");
  }

  function renderVoices(voices) {
    const ids = new Set(voices.map(voice => voice.id));
    const select = el("VcVoice");
    if (!ids.has(ui.voiceId)) ui.voiceId = voices.length ? voices[0].id : "";
    const signature = JSON.stringify([voices.map(voice => [voice.id, voice.name, voice.has_index, voice.size, voice.index_name]), ui.voiceId]);
    if (signature !== ui.voicesSig) {
      ui.voicesSig = signature;
      select.replaceChildren();
      const placeholder = document.createElement("option");
      placeholder.value = "";
      placeholder.textContent = voices.length ? "选择目标音色" : "先上传 .pth 音色";
      select.append(placeholder);
      for (const voice of voices) {
        const option = document.createElement("option");
        option.value = voice.id;
        option.textContent = voice.name + (voice.has_index ? " · 含索引" : " · 无索引");
        select.append(option);
      }
      select.value = ui.voiceId;
      el("VoiceCount").textContent = voices.length ? "· " + voices.length + " 个" : "";
      if (!voices.length) {
        const none = document.createElement("p");
        none.className = "audio-none";
        none.textContent = "还没有音色。上传训练好的 .pth 后即可用于转换。";
        el("VoiceList").replaceChildren(none);
      } else {
        el("VoiceList").replaceChildren(...voices.map(voice => {
          const row = document.createElement("div");
          row.className = "audio-voice-item" + (voice.id === ui.voiceId ? " active" : "");
          const info = document.createElement("div");
          info.className = "audio-ref-info";
          const name = document.createElement("b");
          name.textContent = voice.name;
          name.title = voice.name;
          const meta = document.createElement("small");
          meta.textContent = formatBytes(voice.size) + (voice.has_index ? " · 索引 " + voice.index_name : " · 无索引");
          info.append(name, meta);
          const remove = document.createElement("button");
          remove.type = "button";
          remove.className = "plain audio-ref-del";
          remove.textContent = "移除";
          remove.onclick = () => deleteVoice(voice);
          row.append(info, remove);
          return row;
        }));
      }
    }
    updateVoiceMeta();
  }

  function showOutput(item, autoplay = false) {
    if (!item) return;
    ui.activeOutput = item.name;
    el("Now").hidden = false;
    el("Empty").hidden = true;
    el("NowTitle").textContent = item.title || item.name;
    el("NowMeta").textContent = [engineLabel(item), fmtDuration(item.duration), fmtTime(item.created)].filter(Boolean).join(" · ");
    const player = el("Player");
    const sourceUrl = item.url || (api + "outputs/" + encodeURIComponent(item.name));
    if (player.dataset.src !== sourceUrl) {
      player.dataset.src = sourceUrl;
      player.src = sourceUrl;
      player.load();
    }
    const download = el("Download");
    download.href = item.download || (sourceUrl + "?download=1");
    download.setAttribute("download", item.name);
    download.hidden = false;
    if (autoplay) {
      const playing = player.play();
      if (playing && playing.catch) playing.catch(() => {});
    }
  }

  function clearOutput() {
    ui.activeOutput = "";
    const player = el("Player");
    player.pause();
    delete player.dataset.src;
    player.removeAttribute("src");
    player.load();
    el("Now").hidden = true;
    el("Empty").hidden = false;
    el("Download").hidden = true;
  }

  function renderOutputs(outputs) {
    const signature = JSON.stringify(outputs.map(item => [item.name, item.title, item.created, item.duration, item.size]));
    if (signature !== ui.outputsSig) {
      ui.outputsSig = signature;
      el("OutputCount").textContent = outputs.length + " 条";
      if (!outputs.length) {
        const none = document.createElement("p");
        none.className = "audio-none";
        none.textContent = "还没有生成记录。";
        el("History").replaceChildren(none);
      } else {
        el("History").replaceChildren(...outputs.map(item => {
          const row = document.createElement("div");
          row.className = "audio-history-item" + (item.name === ui.activeOutput ? " active" : "");
          row.dataset.name = item.name;
          const info = document.createElement("div");
          info.className = "audio-history-info";
          const title = document.createElement("b");
          title.textContent = item.title || item.name;
          title.title = item.title || item.name;
          const meta = document.createElement("small");
          meta.textContent = [engineShort(item), fmtDuration(item.duration), fmtTime(item.created), formatBytes(item.size)].filter(Boolean).join(" · ");
          info.append(title, meta);
          const actions = document.createElement("div");
          actions.className = "audio-history-actions";
          const play = document.createElement("button");
          play.type = "button";
          play.className = "btn btn-soft btn-sm";
          play.textContent = "播放";
          play.onclick = () => {
            const itemNow = (ui.data?.outputs || []).find(entry => entry.name === item.name) || item;
            showOutput(itemNow, true);
            highlightHistory();
          };
          const download = document.createElement("a");
          download.className = "btn btn-soft btn-sm";
          download.href = item.download;
          download.setAttribute("download", item.name);
          download.textContent = "下载";
          const remove = document.createElement("button");
          remove.type = "button";
          remove.className = "plain audio-ref-del";
          remove.textContent = "删除";
          remove.onclick = () => deleteOutput(item);
          actions.append(play, download, remove);
          row.append(info, actions);
          return row;
        }));
      }
    }
    highlightHistory();
  }

  function highlightHistory() {
    for (const row of el("History").querySelectorAll(".audio-history-item")) {
      row.classList.toggle("active", row.dataset.name === ui.activeOutput);
    }
  }

  function renderJob(data) {
    const state = data.state || "idle";
    const running = state === "running" || state === "stopping";
    const label = state === "running" ? "进行中" : state === "stopping" ? "正在停止" : state === "done" ? "已完成" : state === "error" ? "失败" : state === "stopped" ? "已停止" : "空闲";
    el("State").textContent = (data.message || "等待开始") + (running && Number.isFinite(Number(data.progress)) ? " · " + label + " " + Math.round(Number(data.progress) || 0) + "%" : "");
    el("State").dataset.state = state;
    if (el("TaskCard")) el("TaskCard").dataset.state = state;
    el("Stop").hidden = state !== "running";
    el("Progress").hidden = !running;
    if (running) el("Progress").value = Number(data.progress) || 0;
    const netEl = el("Net");
    const net = running ? data.net : null;
    if (netEl && net && typeof net === "object") {
      const items = [];
      const addItem = (label, value) => {
        const span = document.createElement("span");
        span.textContent = label + " ";
        const strong = document.createElement("b");
        strong.textContent = value;
        span.append(strong);
        items.push(span);
      };
      addItem("实时网速", fmtSpeed(net.speed_bps));
      const dl = Number(net.downloaded_bytes) || 0;
      const total = Number(net.total_bytes) || 0;
      if (total > 0) addItem("本阶段已下", formatBytes(dl) + " / 约 " + formatBytes(total));
      else if (dl > 0) addItem("本阶段已下", formatBytes(dl));
      if (net.eta_seconds !== null && net.eta_seconds !== undefined && Number.isFinite(Number(net.eta_seconds))) {
        addItem("预计剩余", "约 " + fmtEta(net.eta_seconds));
      } else if (total > 0 && dl >= total && Number(net.speed_bps) > 0) {
        addItem("预计剩余", "即将完成");
      } else if (Number(net.speed_bps) > 0) {
        addItem("预计剩余", "计算中…");
      } else {
        addItem("预计剩余", "等待网络/解压中");
      }
      if (Number(net.elapsed_seconds) >= 1) addItem("已用时", fmtEta(net.elapsed_seconds));
      netEl.replaceChildren(...items);
      netEl.hidden = false;
    } else if (netEl) {
      netEl.hidden = true;
      netEl.replaceChildren();
    }
    updateLogBox("audioLogs", data.logs || []);
    const logBox = el("LogBox");
    logBox.hidden = !(data.logs && data.logs.length);
    if (state === "error") logBox.open = true;
  }

  function updateButtons() {
    const runtime = ui.data?.runtime || {};
    const blocked = isBusy() || stateRunning();
    const engine = currentEngine();
    let engineReady = !!runtime.tts_ready;
    if (engine === "sovits") engineReady = !!(runtime.sovits_runtime && runtime.ffmpeg);
    else if (engine === "qwen") engineReady = !!(runtime.qwen_runtime && runtime.ffmpeg);
    const refsCount = orderedSelected().length;
    const hasText = !!el("Text").value.trim();
    el("TtsStart").disabled = blocked || !engineReady || refsCount === 0 || !hasText;
    el("VcStart").disabled = blocked || !runtime.rvc_ready || !ui.sourceId || !ui.voiceId;
    if (el("TrainStart")) {
      el("TrainStart").disabled = blocked || !runtime.rvc_ready || refsCount === 0 || !el("TrainName").value.trim();
    }
    const setReason = (id, text) => {
      const node = el(id);
      if (!node) return;
      node.textContent = text || "";
      node.hidden = !text;
    };
    const busyMsg = stateRunning()
      ? (ui.data?.mode === "install" ? "正在安装语音引擎，完成后即可开始" : "当前有语音任务进行中，请等待完成")
      : isBusy() ? "工作台有其他任务或上传进行中，请稍候" : "";
    const engineName = engine === "sovits" ? "GPT-SoVITS v2" : engine === "qwen" ? "Qwen3-TTS" : "VoxCPM2";
    const ttsReason = busyMsg
      || (!engineReady ? engineName + " 尚未安装，请在右上角「引擎管理」安装或切换已就绪引擎" : "")
      || (refsCount === 0 ? "请先在上方勾选至少 1 段参考音频" : "")
      || (!hasText ? "请先输入要合成的台词内容" : "");
    setReason("TtsReason", ttsReason);
    const vcReason = busyMsg
      || (!runtime.rvc_ready ? "RVC 引擎尚未安装，请在右上角「引擎管理」安装" : "")
      || (!ui.sourceId ? "请先选择一段原声音频" : "")
      || (!ui.voiceId ? "请先在下方上传或训练一个 RVC 音色" : "");
    setReason("VcReason", vcReason);
    const trainReason = busyMsg
      || (!runtime.rvc_ready ? "RVC 引擎尚未安装，请在右上角「引擎管理」安装" : "")
      || (refsCount === 0 ? "请先在上方勾选至少 1 段干声素材" : "")
      || (!el("TrainName")?.value.trim() ? "请先输入音色名称" : "");
    setReason("TrainReason", trainReason);
    if (el("RefDeleteSel")) el("RefDeleteSel").disabled = isBusy() || orderedSelected().length === 0;
    syncInstallButton();
  }

  function syncEngineFields() {
    const engine = currentEngine();
    const pills = el("TtsEnginePills");
    if (pills) {
      for (const btn of pills.querySelectorAll("[data-tts-engine]")) {
        btn.setAttribute("aria-checked", String(btn.dataset.ttsEngine === engine));
      }
    }
    el("RefTextFields").hidden = engine === "voxcpm";
    el("SovitsFields").hidden = engine !== "sovits";
    el("QwenFields").hidden = engine !== "qwen";
    el("SovitsAdvanced").hidden = engine !== "sovits";
    el("QwenAdvanced").hidden = engine !== "qwen";
    el("VoxAdvanced").hidden = engine !== "voxcpm";
    const badge = el("TtsBadge");
    const desc = el("TtsDesc");
    if (engine === "qwen") {
      badge.textContent = "Qwen3-TTS · 3 秒参考 · 10 语言";
      desc.textContent = "勾选第一段参考音频并输入台词，Qwen3-TTS Base 会用其音色合成中文、英文、日文、韩文、德文、法文、俄文、葡萄牙文、西班牙文或意大利文语音。填写第一段参考的准确台词走 ICL 模式，相似度更高；不填则只用声纹特征（x-vector）克隆。";
    } else if (engine === "voxcpm") {
      badge.textContent = "VoxCPM2 · 30 语言零样本克隆";
      desc.textContent = "勾选参考音频并输入台词，VoxCPM2 会按参考音色生成新的中文、英文或其他语言语音。多段参考会按顺序合并为同一音色的提示（最多取前 45 秒）。";
    } else {
      badge.textContent = "GPT-SoVITS v2 · 零样本克隆";
      desc.textContent = "勾选参考音频并输入台词，GPT-SoVITS 会用第一段参考音色生成新的中文、英文、日文、粤语或韩语语音。填写第一段参考的准确台词可明显提升相似度；不填也能用无参考台词模式合成。";
    }
    updateTtsHint();
    updateButtons();
  }

  function renderAudioFiles(data) {
    const refs = data.refs || [];
    const voices = data.voices || [];
    const outputs = data.outputs || [];
    window.setAudioFileCount?.(refs.length + voices.length + outputs.length);

    const refsCount = byId("filesAudioRefsCount");
    const refsList = byId("filesAudioRefsList");
    if (refsCount) refsCount.textContent = refs.length + " 段";
    const rSig = JSON.stringify(refs.map(r => [r.id, r.name, r.duration, r.size]));
    if (refsList && rSig !== ui.filesRefsSig) {
      ui.filesRefsSig = rSig;
      if (!refs.length) {
        const none = document.createElement("p");
        none.className = "audio-none";
        none.textContent = "还没有参考音频素材。";
        refsList.replaceChildren(none);
      } else {
        refsList.replaceChildren(...refs.map(ref => {
          const row = document.createElement("div");
          row.className = "audio-ref-item";
          const top = document.createElement("div");
          top.className = "audio-ref-top";
          const info = document.createElement("div");
          info.className = "audio-ref-info";
          const b = document.createElement("b");
          b.textContent = ref.name;
          b.title = ref.name;
          const small = document.createElement("small");
          small.textContent = fmtDuration(ref.duration) + " · " + formatBytes(ref.size);
          info.append(b, small);
          const rename = document.createElement("button");
          rename.type = "button";
          rename.className = "plain";
          rename.textContent = "重命名";
          rename.onclick = () => renameRef(ref);
          const del = document.createElement("button");
          del.type = "button";
          del.className = "plain audio-ref-del";
          del.textContent = "删除";
          del.onclick = () => deleteRef(ref);
          top.append(info, rename, del);
          const player = document.createElement("audio");
          player.controls = true;
          player.preload = "none";
          player.src = ref.url;
          row.append(top, player);
          return row;
        }));
      }
    }

    const voicesCount = byId("filesAudioVoicesCount");
    const voicesList = byId("filesAudioVoicesList");
    if (voicesCount) voicesCount.textContent = voices.length + " 个";
    const vSig = JSON.stringify(voices.map(v => [v.id, v.name, v.has_index, v.size]));
    if (voicesList && vSig !== ui.filesVoicesSig) {
      ui.filesVoicesSig = vSig;
      if (!voices.length) {
        const none = document.createElement("p");
        none.className = "audio-none";
        none.textContent = "还没有 RVC 音色模型。";
        voicesList.replaceChildren(none);
      } else {
        voicesList.replaceChildren(...voices.map(voice => {
          const row = document.createElement("div");
          row.className = "audio-voice-item";
          const info = document.createElement("div");
          info.className = "audio-ref-info";
          const b = document.createElement("b");
          b.textContent = voice.name;
          b.title = voice.name;
          const small = document.createElement("small");
          small.textContent = [formatBytes(voice.size), voice.has_index ? "含 .index 索引" : "无索引"].filter(Boolean).join(" · ");
          info.append(b, small);
          const del = document.createElement("button");
          del.type = "button";
          del.className = "plain audio-ref-del";
          del.textContent = "删除";
          del.onclick = () => deleteVoice(voice);
          row.append(info, del);
          return row;
        }));
      }
    }

    const outsCount = byId("filesAudioOutputsCount");
    const outsList = byId("filesAudioOutputsList");
    if (outsCount) outsCount.textContent = outputs.length + " 条";
    const oSig = JSON.stringify(outputs.map(o => [o.name, o.title, o.duration, o.size, o.created]));
    if (outsList && oSig !== ui.filesOutputsSig) {
      ui.filesOutputsSig = oSig;
      if (!outputs.length) {
        const none = document.createElement("p");
        none.className = "audio-none";
        none.textContent = "还没有语音成品记录。";
        outsList.replaceChildren(none);
      } else {
        outsList.replaceChildren(...outputs.map(item => {
          const row = document.createElement("div");
          row.className = "audio-ref-item";
          const top = document.createElement("div");
          top.className = "audio-ref-top";
          const info = document.createElement("div");
          info.className = "audio-ref-info";
          const b = document.createElement("b");
          b.textContent = item.title || item.name;
          b.title = item.title || item.name;
          const small = document.createElement("small");
          small.textContent = [engineShort(item), fmtDuration(item.duration), fmtTime(item.created), formatBytes(item.size)].filter(Boolean).join(" · ");
          info.append(b, small);
          const actions = document.createElement("div");
          actions.className = "audio-history-actions";
          const dl = document.createElement("a");
          dl.className = "btn btn-soft btn-sm";
          dl.href = item.download || (api + "outputs/" + encodeURIComponent(item.name) + "?download=1");
          dl.setAttribute("download", item.name);
          dl.textContent = "下载 WAV";
          const del = document.createElement("button");
          del.type = "button";
          del.className = "plain audio-ref-del";
          del.textContent = "删除";
          del.onclick = () => deleteOutput(item);
          actions.append(dl, del);
          top.append(info, actions);
          const player = document.createElement("audio");
          player.controls = true;
          player.preload = "none";
          player.src = item.url || (api + "outputs/" + encodeURIComponent(item.name));
          row.append(top, player);
          return row;
        }));
      }
    }
  }

  async function refresh(force = false) {
    if (ui.fetching) return;
    if (!force && document.hidden) return;
    const filesAudioOpen = !byId("paneFiles").hidden && !byId("filesAudio")?.hidden;
    if (!force && byId("paneAudio").hidden && !filesAudioOpen && !stateRunning()) return;
    ui.fetching = true;
    try {
      const data = await json(api + "status", { timeout: 30000 });
      ui.data = data;
      renderRuntime(data.runtime || {});
      renderRefs(data.refs || []);
      renderVoices(data.voices || []);
      renderOutputs(data.outputs || []);
      renderAudioFiles(data);
      renderJob(data);
      if (ui.activeOutput && !data.outputs.some(item => item.name === ui.activeOutput)) clearOutput();
      if (data.state === "done" && data.output && data.output.name !== ui.outputShown &&
          data.outputs.some(item => item.name === data.output.name)) {
        ui.outputShown = data.output.name;
        showOutput(data.output, !ui.firstStatus && !byId("paneAudio").hidden && !document.hidden);
      }
      if (data.state === "done" && data.voice && data.voice.id && data.voice.id !== ui.lastTrainedVoice &&
          (data.voices || []).some(item => item.id === data.voice.id)) {
        ui.lastTrainedVoice = data.voice.id;
        ui.voiceId = data.voice.id;
        el("VcVoice").value = data.voice.id;
        updateVoiceMeta();
        if (!ui.firstStatus) showToast("音色「" + data.voice.name + "」训练完成，已自动选中");
      }
      if (!ui.activeOutput && (data.outputs || []).length) {
        showOutput(data.outputs[0], false);
        highlightHistory();
      }
      ui.firstStatus = false;
    } catch (error) {
      if (force) showToast("读取语音状态失败：" + error.message);
      el("State").textContent = "读取语音状态失败：" + (error && error.message ? error.message : error) + "，正在重试…";
    } finally {
      ui.fetching = false;
      updateButtons();
    }
  }

  async function renameRef(ref) {
    if (isBusy()) return showToast("请等待当前任务结束");
    const next = prompt("输入新的音频名称（扩展名会自动保留）：", ref.name);
    if (next === null) return;
    const trimmed = next.trim();
    if (!trimmed || trimmed === ref.name) return;
    try {
      const data = await json(api + "refs/" + encodeURIComponent(ref.id), {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: trimmed }),
      });
      showToast("已重命名为「" + (data.ref?.name || trimmed) + "」");
    } catch (error) { showToast(error.message); }
    await refresh(true);
  }

  async function deleteRef(ref) {
    if (isBusy()) return showToast("请等待当前任务结束");
    if (!confirm("移除参考音频「" + ref.name + "」？")) return;
    try {
      await json(api + "refs/" + encodeURIComponent(ref.id), { method: "DELETE" });
      ui.selectedRefs.delete(ref.id);
      ui.knownRefs.delete(ref.id);
      showToast("已移除参考音频");
    } catch (error) { showToast(error.message); }
    await refresh(true);
  }

  async function deleteVoice(voice) {
    if (isBusy()) return showToast("请等待当前任务结束");
    if (!confirm("移除音色「" + voice.name + "」？模型与索引文件都会被删除。")) return;
    try {
      await json(api + "voices/" + encodeURIComponent(voice.id), { method: "DELETE" });
      if (ui.voiceId === voice.id) ui.voiceId = "";
      showToast("已移除音色");
    } catch (error) { showToast(error.message); }
    await refresh(true);
  }

  async function deleteOutput(item) {
    if (isBusy()) return showToast("请等待当前任务结束");
    if (!confirm("删除成品「" + (item.title || item.name) + "」？")) return;
    try {
      await json(api + "outputs/" + encodeURIComponent(item.name), { method: "DELETE" });
      if (ui.activeOutput === item.name) {
        ui.activeOutput = "";
        ui.outputShown = "";
        clearOutput();
      }
      showToast("已删除成品");
    } catch (error) { showToast(error.message); }
    await refresh(true);
    if (!ui.activeOutput && (ui.data?.outputs || []).length) {
      showOutput(ui.data.outputs[0], false);
      highlightHistory();
    }
  }

  async function uploadRefs(files) {
    if (!files.length) return;
    const maxRefs = ui.data?.limits?.max_refs || 8;
    const current = (ui.data?.refs || []).length;
    let remaining = Math.max(0, maxRefs - current);
    if (!remaining) {
      el("RefInput").value = "";
      if (el("RefInput")._refreshDrop) el("RefInput")._refreshDrop();
      return showToast("参考音频最多保留 " + maxRefs + " 段，请先移除不用的片段");
    }
    const queue = Array.from(files).slice(0, remaining);
    if (files.length > remaining) showToast("最多保留 " + maxRefs + " 段参考音频，已跳过多余文件");
    const limit = ui.data?.limits?.ref_limit || 100 * 1024**2;
    ui.uploading += queue.length;
    updateButtons();
    let index = 0;
    for (const file of queue) {
      index++;
      if (file.size > limit) {
        showToast("「" + file.name + "」超过 100 MB，已跳过");
        ui.uploading = Math.max(0, ui.uploading - 1);
        continue;
      }
      const msg = el("RefMsg");
      const vcMsg = el("VcRefMsg");
      const setMsg = text => {
        msg.textContent = text;
        if (vcMsg) vcMsg.textContent = text;
      };
      try {
        setMsg("正在上传 " + index + " / " + queue.length + "：" + file.name + " · 0%");
        const data = await uploadFile(api + "refs?filename=" + encodeURIComponent(file.name), file, (loaded, total) => {
          setMsg("正在上传 " + index + " / " + queue.length + "：" + file.name + " · " + Math.round(loaded * 100 / total) + "%");
        });
        ui.selectedRefs.add(data.ref.id);
        ui.knownRefs.add(data.ref.id);
        if (ui.activeMode === "vc") ui.sourceId = data.ref.id;
        setMsg("已上传：" + data.ref.name);
        showToast("已上传音频：" + data.ref.name);
      } catch (error) {
        setMsg("「" + file.name + "」上传失败：" + error.message);
        showToast("「" + file.name + "」上传失败：" + error.message);
      } finally {
        ui.uploading = Math.max(0, ui.uploading - 1);
        updateButtons();
      }
    }
    el("RefInput").value = "";
    if (el("RefInput")._refreshDrop) el("RefInput")._refreshDrop();
    await refresh(true);
  }

  async function uploadVoice(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pth")) return showToast("请选择 RVC 的 .pth 音色模型");
    if (file.size > (ui.data?.limits?.voice_model_limit || 600 * 1024**2)) return showToast("音色模型不能超过 600 MB");
    const msg = el("VoiceMsg");
    const fileMsg = byId("filesAudioVoiceMsg");
    const setMsg = text => {
      msg.textContent = text;
      if (fileMsg) fileMsg.textContent = text;
    };
    ui.uploading++;
    updateButtons();
    try {
      setMsg("正在上传音色模型：" + file.name + " · 0%");
      const data = await uploadFile(api + "voices?filename=" + encodeURIComponent(file.name), file, (loaded, total) => {
        setMsg("正在上传音色模型：" + file.name + " · " + Math.round(loaded * 100 / total) + "%");
      });
      ui.voiceId = data.voice.id;
      setMsg("已上传音色：" + data.voice.name + (data.voice.has_index ? "（含索引）" : "（未配索引）"));
      showToast("已上传 RVC 音色：" + data.voice.name);
    } catch (error) {
      setMsg("音色上传失败：" + error.message);
      showToast("音色上传失败：" + error.message);
    } finally {
      ui.uploading = Math.max(0, ui.uploading - 1);
      el("VoiceInput").value = "";
      if (el("VoiceInput")._refreshDrop) el("VoiceInput")._refreshDrop();
      await refresh(true);
    }
  }

  async function uploadIndex(file) {
    if (!file) return;
    if (!ui.voiceId) return showToast("请先选择或上传一个目标音色，再上传它的 .index");
    if (!file.name.toLowerCase().endsWith(".index")) return showToast("请选择 RVC 的 .index 检索索引文件");
    if (file.size > (ui.data?.limits?.voice_index_limit || 600 * 1024**2)) return showToast("索引文件不能超过 600 MB");
    const msg = el("VoiceMsg");
    ui.uploading++;
    updateButtons();
    try {
      msg.textContent = "正在上传索引：" + file.name + " · 0%";
      const data = await uploadFile(api + "voices/" + encodeURIComponent(ui.voiceId) + "/index?filename=" + encodeURIComponent(file.name), file, (loaded, total) => {
        msg.textContent = "正在上传索引：" + file.name + " · " + Math.round(loaded * 100 / total) + "%";
      });
      msg.textContent = "已为「" + data.voice.name + "」上传索引：" + file.name;
      showToast("已上传检索索引");
    } catch (error) {
      msg.textContent = "索引上传失败：" + error.message;
      showToast("索引上传失败：" + error.message);
    } finally {
      ui.uploading = Math.max(0, ui.uploading - 1);
      el("IndexInput").value = "";
      if (el("IndexInput")._refreshDrop) el("IndexInput")._refreshDrop();
      await refresh(true);
    }
  }

  el("RefInput").onchange = event => {
    const files = Array.from(event.target.files || []);
    if (files.length) uploadRefs(files);
  };
  el("VoiceInput").onchange = event => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (event.target._refreshDrop) event.target._refreshDrop();
    uploadVoice(file);
  };
  el("IndexInput").onchange = event => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (event.target._refreshDrop) event.target._refreshDrop();
    uploadIndex(file);
  };
  el("Text").addEventListener("input", updateButtons);
  el("Engine").onchange = () => syncEngineFields();
  el("VcSource").onchange = event => { ui.sourceId = event.target.value; updateButtons(); };
  el("VcVoice").onchange = event => {
    ui.voiceId = event.target.value;
    ui.voicesSig = "";
    renderVoices(ui.data?.voices || []);
    updateButtons();
  };
  if (el("InstallSelect")) {
    for (const input of el("InstallSelect").querySelectorAll('input[name="audioInstallEngine"]')) {
      input.onchange = () => {
        input.dataset.userTouched = "1";
        if (el("RefDeleteSel")) el("RefDeleteSel").disabled = isBusy() || orderedSelected().length === 0;
    syncInstallButton();
      };
    }
  }
  el("InstallBtn").onclick = async () => {
    if (isBusy() || stateRunning()) return;
    const engines = selectedInstallEngines();
    if (!engines.length) return showToast("请先勾选要安装的语音引擎");
    try {
      await json(api + "install", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ engines }),
        timeout: 30000,
      });
      showToast("已开始安装所选语音引擎");
      await refresh(true);
    } catch (error) { showToast(error.message); }
  };
  el("Stop").onclick = async () => {
    try {
      await json(api + "stop", { method: "POST" });
      showToast("已发送停止信号");
      await refresh(true);
    } catch (error) { showToast(error.message); }
  };
  el("TtsForm").onsubmit = async event => {
    event.preventDefault();
    if (isBusy() || stateRunning()) return showToast("请等待当前任务结束");
    const refs = orderedSelected().map(ref => ref.id);
    if (!refs.length) return showToast("请至少勾选一段参考音频");
    const text = el("Text").value.trim();
    if (!text) return showToast("请输入要生成的文字");
    const engine = currentEngine();
    const payload = { engine, text, refs, speed_factor: Number(el("Speed").value) };
    if (engine === "voxcpm") {
      payload.steps = Number(el("Steps").value);
      payload.cfg = Number(el("Cfg").value);
    } else if (engine === "qwen") {
      Object.assign(payload, {
        qwen_model: el("QwenModel").value,
        ref_text: el("RefText").value.trim(),
        text_lang: el("QwenLang").value,
        temperature: Number(el("QwenTemperature").value),
        top_k: Number(el("QwenTopK").value),
        repetition_penalty: Number(el("QwenRepetition").value),
        seed: Number(el("QwenSeed").value),
      });
    } else {
      Object.assign(payload, {
        ref_text: el("RefText").value.trim(),
        text_lang: el("TextLang").value,
        prompt_lang: el("PromptLang").value,
        temperature: Number(el("Temperature").value),
        top_k: Number(el("TopK").value),
        repetition_penalty: Number(el("Repetition").value),
        seed: Number(el("Seed").value),
      });
    }
    el("TtsStart").disabled = true;
    try {
      await json(api + "tts", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
      });
      showToast("已提交克隆语音任务");
      await refresh(true);
    } catch (error) {
      showToast(error.message);
      updateButtons();
    }
  };
  el("VcForm").onsubmit = async event => {
    event.preventDefault();
    if (isBusy() || stateRunning()) return showToast("请等待当前任务结束");
    if (!ui.sourceId) return showToast("请选择一段原声音频");
    if (!ui.voiceId) return showToast("请选择目标 RVC 音色");
    const speakerRaw = el("Speaker").value.trim();
    const payload = {
      input: ui.sourceId, voice: ui.voiceId,
      pitch: Number(el("Pitch").value), f0_method: el("F0").value,
      index_rate: Number(el("IndexRate").value), rms_mix_rate: Number(el("Rms").value),
      protect: Number(el("Protect").value), resample_sr: Number(el("Resample").value),
      speaker_id: speakerRaw === "" ? null : Number(speakerRaw),
    };
    el("VcStart").disabled = true;
    try {
      await json(api + "vc", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
      });
      showToast("已提交音色转换任务");
      await refresh(true);
    } catch (error) {
      showToast(error.message);
      updateButtons();
    }
  };

  if (el("TrainName")) el("TrainName").oninput = () => updateButtons();
  if (el("TrainForm")) {
    el("TrainForm").onsubmit = async event => {
      event.preventDefault();
      if (isBusy() || stateRunning()) return showToast("请等待当前任务结束");
      const name = el("TrainName").value.trim();
      if (!name) return showToast("请输入要训练的音色名称");
      const refs = orderedSelected().map(ref => ref.id);
      if (!refs.length) return showToast("请至少勾选一段参考音频作为训练素材");
      const payload = {
        name,
        refs,
        sr: el("TrainSr").value,
        epochs: Number(el("TrainEpochs").value),
        batch_size: Number(el("TrainBatch").value),
        save_every: Number(el("TrainSaveEvery").value),
        f0_method: el("TrainF0").value,
        cache_gpu: !!el("TrainCacheGpu").checked,
      };
      el("TrainStart").disabled = true;
      try {
        await json(api + "train_voice", {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
        });
        showToast("已开始训练音色「" + name + "」");
        await refresh(true);
      } catch (error) {
        showToast(error.message);
        updateButtons();
      }
    };
  }

  function setAudioMode(mode) {
    const next = mode === "vc" || mode === "train" ? mode : "tts";
    ui.activeMode = next;
    const map = { tts: "TtsCard", vc: "VcCard", train: "TrainCard" };
    for (const [key, id] of Object.entries(map)) {
      const panel = el(id);
      if (panel) panel.hidden = key !== next;
    }
    const bar = el("ModeBar");
    if (bar) {
      for (const tab of bar.querySelectorAll("[data-audio-mode]")) {
        tab.setAttribute("aria-selected", String(tab.dataset.audioMode === next));
      }
    }
  }
  const modeBar = el("ModeBar");
  if (modeBar) {
    const tabs = Array.from(modeBar.querySelectorAll("[data-audio-mode]"));
    for (const tab of tabs) {
      tab.onclick = () => setAudioMode(tab.dataset.audioMode);
      tab.onkeydown = event => {
        const idx = tabs.indexOf(tab);
        if (event.key === "ArrowRight") { event.preventDefault(); const n = tabs[(idx + 1) % tabs.length]; n.focus(); setAudioMode(n.dataset.audioMode); }
        else if (event.key === "ArrowLeft") { event.preventDefault(); const n = tabs[(idx - 1 + tabs.length) % tabs.length]; n.focus(); setAudioMode(n.dataset.audioMode); }
      };
    }
  }
  const toggleDrawer = force => {
    const drawer = el("EngineCard");
    const toggle = el("EngineToggle");
    if (!drawer || !toggle) return;
    ui.engineDrawerTouched = true;
    const open = typeof force === "boolean" ? force : drawer.hidden;
    drawer.hidden = !open;
    toggle.setAttribute("aria-expanded", String(open));
  };
  if (el("EngineToggle")) el("EngineToggle").onclick = () => toggleDrawer();
  if (el("EngineClose")) el("EngineClose").onclick = () => toggleDrawer(false);
  if (el("TtsEnginePills")) {
    for (const btn of el("TtsEnginePills").querySelectorAll("[data-tts-engine]")) {
      btn.onclick = () => {
        el("Engine").value = btn.dataset.ttsEngine;
        syncEngineFields();
      };
    }
  }
  const syncTextCount = () => {
    if (el("TextCount")) el("TextCount").textContent = el("Text").value.length + " / 3000";
  };
  el("Text").addEventListener("input", syncTextCount);
  syncTextCount();
  const syncPresetChips = (attr, inputId) => {
    const raw = String(el(inputId)?.value ?? "").trim();
    const num = Number(raw);
    for (const chip of document.querySelectorAll("#paneAudio [" + attr + "]")) {
      const target = chip.getAttribute(attr);
      const matched = raw !== "" && Number.isFinite(num) && Number.isFinite(Number(target))
        ? Math.abs(num - Number(target)) < 1e-6
        : target === raw;
      chip.setAttribute("aria-pressed", String(matched));
    }
  };
  for (const chip of document.querySelectorAll("#paneAudio [data-speed]")) {
    chip.onclick = () => { el("Speed").value = chip.dataset.speed; syncPresetChips("data-speed", "Speed"); };
  }
  if (el("Speed")) {
    el("Speed").addEventListener("input", () => syncPresetChips("data-speed", "Speed"));
    syncPresetChips("data-speed", "Speed");
  }
  for (const chip of document.querySelectorAll("#paneAudio [data-pitch]")) {
    chip.onclick = () => { el("Pitch").value = chip.dataset.pitch; syncPresetChips("data-pitch", "Pitch"); };
  }
  el("Pitch").addEventListener("input", () => syncPresetChips("data-pitch", "Pitch"));
  syncPresetChips("data-pitch", "Pitch");
  for (const chip of document.querySelectorAll("#paneAudio [data-epochs]")) {
    chip.onclick = () => { el("TrainEpochs").value = chip.dataset.epochs; syncPresetChips("data-epochs", "TrainEpochs"); };
  }
  if (el("TrainEpochs")) {
    el("TrainEpochs").addEventListener("input", () => syncPresetChips("data-epochs", "TrainEpochs"));
    syncPresetChips("data-epochs", "TrainEpochs");
  }
  if (el("RefSelectAll")) {
    el("RefSelectAll").onclick = () => {
      for (const ref of ui.data?.refs || []) ui.selectedRefs.add(ref.id);
      renderRefs(ui.data?.refs || []);
      updateButtons();
    };
  }
  if (el("RefSelectNone")) {
    el("RefSelectNone").onclick = () => {
      ui.selectedRefs.clear();
      renderRefs(ui.data?.refs || []);
      updateButtons();
    };
  }
  if (el("RefDeleteSel")) {
    el("RefDeleteSel").onclick = async () => {
      if (isBusy()) return showToast("请等待当前任务结束");
      const chosen = orderedSelected();
      if (!chosen.length) return;
      if (!confirm("确定删除已选的 " + chosen.length + " 段参考音频？")) return;
      let removed = 0;
      for (const ref of chosen) {
        try {
          await json(api + "refs/" + encodeURIComponent(ref.id), { method: "DELETE" });
          ui.selectedRefs.delete(ref.id);
          ui.knownRefs.delete(ref.id);
          removed++;
        } catch (error) {
          showToast("移除「" + ref.name + "」失败：" + error.message);
          break;
        }
      }
      if (removed) showToast("已批量删除 " + removed + " 段参考音频");
      await refresh(true);
    };
  }

  setAudioMode("tts");

  window.refreshAudio = refresh;
  syncEngineFields();
  refresh(true);
  setInterval(() => {
    const active = !byId("paneAudio").hidden;
    if (!document.hidden && (active || stateRunning())) refresh();
  }, 1500);
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && (!byId("paneAudio").hidden || stateRunning())) refresh();
  });
})();
