/* HalluLLM 的页面历史：普通刷新恢复，hub 与独立页的 ?reset=1 清除。 */
"use strict";

var HalluHistory = (() => {
  const KEY = "hallullm.workbench.history.v1";
  const reset = new URLSearchParams(location.search).get("reset") === "1";
  if (reset) {
    try { localStorage.removeItem(KEY); } catch { /* 浏览器禁用存储时仍可使用页面 */ }
  }

  let data = {};
  if (!reset) {
    try {
      const saved = JSON.parse(localStorage.getItem(KEY) || "null");
      if (saved && saved.version === 1 && typeof saved === "object") data = saved;
    } catch { /* 损坏的历史不阻止工作台启动 */ }
  }

  return {
    read(section) { return data[section] ?? null; },
    write(section, value) {
      data[section] = value;
      try { localStorage.setItem(KEY, JSON.stringify({ ...data, version: 1 })); }
      catch (error) { console.warn("HalluLLM history could not be saved", error); }
    },
  };
})();
