// 라이브 데모 녹화: 설치된 Google Chrome(headless)으로 demo 페이지 장면을 하나씩 실제 실행하며 녹화한다.
// 사용: NODE_PATH=~/.cache/pptgen/node_modules node demo/record.js [장면키 ...]  → outputs/demo_live/<장면>.webm
const { chromium } = require("playwright"); const fs = require("fs"), path = require("path");
const OUT = path.resolve("outputs/demo_live"); fs.mkdirSync(OUT, { recursive: true });
const ALL = ["red_left", "red_right", "speed110", "arrow", "height", "hyb_noarrow", "hyb_arrow", "hyb_limit"];
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  for (const s of process.argv.slice(2).length ? process.argv.slice(2) : ALL) {
    const ctx = await browser.newContext({ viewport: { width: 1600, height: 900 }, deviceScaleFactor: 1,
      recordVideo: { dir: OUT, size: { width: 1600, height: 900 } } });
    const page = await ctx.newPage(); const t0 = Date.now();
    page.on("console", m => m.type() === "error" && console.log(s, "console:", m.text()));
    await page.goto(`http://127.0.0.1:8765/?s=${s}&auto=1`);
    await page.waitForFunction(() => document.title === "DONE" || document.title.startsWith("ERROR"), null, { timeout: 180000 });
    const title = await page.title(); const v = page.video(); await ctx.close();
    fs.renameSync(await v.path(), `${OUT}/${s}.webm`);
    console.log(s, title, ((Date.now() - t0) / 1000).toFixed(1) + "s");
  }
  await browser.close();
})();
