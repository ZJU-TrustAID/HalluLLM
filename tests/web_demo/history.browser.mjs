// Run with the HalluLLM demo server on DEMO_URL (default http://127.0.0.1:8765).
import assert from "node:assert/strict";
import { launch } from "../../../hub/tests/cdp_browser.mjs";

const base = process.env.DEMO_URL || "http://127.0.0.1:8765/";
const browser = await launch();
try {
  const page = await browser.connect();
  await page.goto(base + "?lang=zh");
  await page.waitFor("hlState.data?.themes.length > 0", "preset content");
  await page.evaluate(`(async () => {
    const key = Object.keys(hlState.data.results).find((item) => item.startsWith("mtp|"));
    hlState.themeId = key.split("|")[1];
    hlState.pageId = "whitebox";
    hlState.methodKey = "mtp";
    await hlGenerateAnswer();
    await hlRunMethod();
    setMode("live");
    state.tab = "blackbox";
    state.method = "factscore";
    renderMethods();
    renderParams();
    document.getElementById("rd-prompt").value = "draft prompt";
    document.getElementById("rd-p-evidence_path").value = "saved evidence";
    addUserMsg("saved prompt");
    const bubble = beginAssistantMsg();
    bubble.textContent = "saved answer";
    commitAssistantAnswer(bubble, {
      prompt: "saved prompt", response: "saved answer", num_tokens: 2,
      latency_seconds: 0.1, generation_key: "saved-key",
      generation_model: "test-model", generation_dtype: "auto",
    });
    showResult({ title: "saved result", tab: "blackbox", method: "p_true",
      payload: { compare: { cards: [{ title: "Score", text: "saved answer",
        risk: 0.2, confidence: 0.8, verdict: "Low", tone: "good",
        metrics: [], active: true }] }, viz: [], warnings: [] } });
  })()`);
  assert.deepEqual(await page.evaluate(`({ preset: hlState.records.length,
    presetResults: Object.values(hlState.resultsByRecord).flat().length,
    live: state.records.length, liveResults: Object.values(state.resultsByRecord).flat().length })`),
  { preset: 1, presetResults: 1, live: 1, liveResults: 1 });

  const beforeReload = await page.evaluate("performance.timeOrigin");
  await page.send("Page.reload", { ignoreCache: true });
  await page.waitFor(`performance.timeOrigin > ${beforeReload} && hlState.data?.themes.length > 0
    && state.records.length === 1 && hlState.records.length === 1
    && document.querySelector("#rd-result").textContent.includes("saved answer")`, "restored history");
  assert.deepEqual(await page.evaluate(`({ mode: modeState.mode,
    presetResults: Object.values(hlState.resultsByRecord).flat().length,
    liveResults: Object.values(state.resultsByRecord).flat().length,
    method: state.method, draft: document.getElementById("rd-prompt").value,
    evidence: document.getElementById("rd-p-evidence_path").value,
    chatRows: document.querySelectorAll("#rd-msglist .rd-msg-row").length,
    resultText: document.querySelector("#rd-result").textContent.includes("saved answer") })`),
  { mode: "live", presetResults: 1, liveResults: 1, method: "factscore",
    draft: "draft prompt", evidence: "saved evidence", chatRows: 1, resultText: true });

  const ids = await page.evaluate(`(async () => {
    setMode("demo");
    hlState.themeId = "long_answer";
    await hlGenerateAnswer();
    hlPickAnswer(hlState.records[0].id);
    savePresetHistory();
    return hlState.records.map(record => record.id);
  })()`);
  for (const language of ["en", "zh"]) {
    await page.evaluate(`setLang("${language}")`);
    await page.waitFor(`lang() === "${language}" && hlState.data?.themes.length && state.records.length`,
      `restore ${language} history`);
    const restored = await page.evaluate(`({
      ids: hlState.records.map(record => record.id),
      target: hlState.targetId,
      result: hlDerived().activeResult?.methodKey,
      live: state.records[0].response,
      chat: Array.from(document.querySelectorAll("#preset-app .hl-msg-text"), node => node.textContent),
      expected: hlState.records.flatMap(record => {
        const theme = hlState.data.themes.find(item => item.id === record.themeId);
        return [theme.prompt, theme.response];
      }),
    })`);
    assert.deepEqual(restored.ids, ids);
    assert.equal(restored.target, ids[0]);
    assert.equal(restored.result, "mtp");
    assert.equal(restored.live, "saved answer");
    assert.deepEqual(restored.chat, restored.expected);
  }

  const beforeReset = await page.evaluate("performance.timeOrigin");
  await page.evaluate(`window.confirm = () => true;
    document.getElementById("standalone-reset").click()`);
  await page.waitFor(`performance.timeOrigin > ${beforeReset} && !location.search.includes("reset=1")
    && hlState.data?.themes.length > 0 && state.records.length === 0
    && hlState.records.length === 0`, "standalone reset");

  await page.evaluate(`document.body.insertAdjacentHTML("beforeend",
    '<iframe id="chapter-iframe" src="/"></iframe>')`);
  await page.waitFor(`!!document.querySelector("#chapter-iframe").contentDocument
    ?.querySelector("#preset-app .hl-shell") && document.querySelector("#chapter-iframe")
    .contentWindow.eval("!!hlState.data?.themes.length")`, "hub frame");
  await page.evaluate(`(() => {
    const frame = document.querySelector("#chapter-iframe").contentWindow;
    frame.eval('hlState.records.push({id:"hub-record",themeId:"hallucinated",prompt:"hub prompt",response:"hub answer"});savePresetHistory()');
  })()`);
  const frameOrigin = await page.evaluate(`document.querySelector("#chapter-iframe")
    .contentWindow.performance.timeOrigin`);
  await page.evaluate(`document.querySelector("#chapter-iframe").src = "/?lang=zh"`);
  await page.waitFor(`document.querySelector("#chapter-iframe").contentWindow.performance.timeOrigin
    > ${frameOrigin} && document.querySelector("#chapter-iframe").contentWindow
    .eval("hlState.records.length") === 1`, "hub ordinary refresh");
  await page.evaluate(`document.querySelector("#chapter-iframe").src = "/?lang=zh&reset=1"`);
  await page.waitFor(`document.querySelector("#chapter-iframe").contentWindow.location.search
    .includes("reset=1") && document.querySelector("#chapter-iframe").contentWindow
    .eval("hlState.records.length") === 0`, "hub reset");
  assert.deepEqual(page.pageErrors, []);
  page.close();
  console.log("PASS HalluLLM history survives refresh and clears on reset");
} finally {
  browser.proc.kill();
}
