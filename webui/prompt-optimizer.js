/* 所有出图 / 视频模型共用的一键提示词优化。中英文输入都会整理成对应模型更好理解的格式。 */
(() => {
  "use strict";
  const entries = [
    {target:"krea", button:"genOptimize", input:"genPrompt", status:"genOptimizeMsg", label:"Krea 2"},
    {target:"gem", button:"gemOptimize", input:"gemPrompt", status:"gemOptimizeMsg", label:"Anima-Gem"},
    {target:"h3", button:"h3Optimize", input:"h3Prompt", status:"h3OptimizeMsg", label:"MINIMAX-H3"},
  ];
  async function run(def) {
    const button = byId(def.button), input = byId(def.input), status = byId(def.status);
    if (!button || !input || button.getAttribute("aria-busy") === "true") return;
    const original = input.value.trim();
    if (!original) {
      status.textContent = "请先写下想让模型画/生成的内容。";
      showToast("请先填写提示词，再点一键优化");
      input.focus();
      return;
    }
    button.setAttribute("aria-busy", "true");
    button.disabled = true;
    const label = button.querySelector(".optimize-label");
    const oldLabel = label ? label.textContent : "";
    if (label) label.textContent = "优化中…";
    status.textContent = "正在把中文 / 英文整理成 " + def.label + " 更容易理解的提示词…";
    try {
      const resp = await request("/api/prompt/optimize", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({prompt: original, target: def.target, language: "auto"}),
      });
      const data = await resp.json();
      if (!data.optimized) throw new Error("没有返回优化后的提示词");
      input.value = data.optimized;
      input.dispatchEvent(new Event("input", {bubbles:true}));
      status.textContent = data.summary || "已优化提示词";
      const unknown = Array.isArray(data.unknown) ? data.unknown : [];
      status.dataset.unknown = unknown.join("|");
      showToast(data.target_label + " 提示词已优化，可直接生成");
      input.focus();
      input.setSelectionRange(input.value.length, input.value.length);
    } catch (e) {
      status.textContent = "优化失败：" + (e.message || e);
      showToast("提示词优化失败：" + (e.message || e));
    } finally {
      button.removeAttribute("aria-busy");
      button.disabled = false;
      if (label) label.textContent = oldLabel || "一键优化提示词";
    }
  }
  for (const def of entries) {
    const button = byId(def.button);
    if (button) button.addEventListener("click", () => run(def));
  }
  window.optimizePromptFor = target => {
    const def = entries.find(item => item.target === target);
    if (def) return run(def);
    return Promise.resolve();
  };
})();
