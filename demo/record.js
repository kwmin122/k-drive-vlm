// 라이브 데모 녹화: 설치된 Google Chrome(headless)으로 demo 페이지 장면을 하나씩 실제 실행하며 녹화한다.
// 덱용: CLIP=1 을 붙이면 1068×600 작은 화면으로 녹화 (판별기 장면은 1068×700)
// HI=1 을 더 붙이면 2배 해상도(화면 2배 + 페이지 zoom 2)로 화면 프레임(PNG)을 받아 ffmpeg로 mp4를 만든다 → outputs/demo_live/<장면>.mp4·.jpg
// 사용: NODE_PATH=~/.cache/pptgen/node_modules node demo/record.js [장면키 ...]  → outputs/demo_live/<장면>.webm
const { chromium } = require("playwright"); const fs = require("fs"), path = require("path"), { execFileSync } = require("child_process");
const OUT = path.resolve("outputs/demo_live"); fs.mkdirSync(OUT, { recursive: true });
const ALL = ["base_red", "v1_noarrow", "v2_yellow", "v3_arrow", "hyb_noarrow"];
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  for (const s of process.argv.slice(2).length ? process.argv.slice(2) : ALL) {
    const clip = !!process.env.CLIP, W = clip ? 1068 : 1600, H = clip ? (s.startsWith("hyb") ? 700 : 600) : 900;
    const hi = !!process.env.HI;
    const Z = hi ? 2 : 1;
    const ctx = await browser.newContext({ viewport: { width: W * Z, height: H * Z }, deviceScaleFactor: 1,
      ...(hi ? {} : { recordVideo: { dir: OUT, size: { width: W, height: H } } }) });
    const page = await ctx.newPage(); const t0 = Date.now();
    const fdir = `${OUT}/${s}_frames`, ts = []; let cdp;
    if (hi) {
      fs.rmSync(fdir, { recursive: true, force: true }); fs.mkdirSync(fdir);
      cdp = await ctx.newCDPSession(page);
      cdp.on("Page.screencastFrame", f => {
        fs.writeFileSync(`${fdir}/${String(ts.length).padStart(5, "0")}.png`, Buffer.from(f.data, "base64"));
        ts.push(f.metadata.timestamp); cdp.send("Page.screencastFrameAck", { sessionId: f.sessionId }).catch(() => {});
      });
      await cdp.send("Page.startScreencast", { format: "png", everyNthFrame: 1 });
    }
    page.on("console", m => m.type() === "error" && console.log(s, "console:", m.text()));
    await page.goto(`http://127.0.0.1:8765/?s=${s}&auto=1` + (clip ? `&clip=1&h=${H}` : "") + (hi ? "&z=2" : ""));
    await page.waitForFunction(() => document.title === "DONE" || document.title.startsWith("ERROR"), null, { timeout: 180000 });
    const title = await page.title();
    if (hi) {
      await page.waitForTimeout(500); await cdp.send("Page.stopScreencast"); await ctx.close();
      // 프레임 사이 실제 시간 간격대로 이어 붙이고, 마지막 화면은 2초 유지
      const L = ["ffconcat version 1.0"], f = i => `file ${String(i).padStart(5, "0")}.png`;
      for (let i = 0; i < ts.length; i++) L.push(f(i), `duration ${(i + 1 < ts.length ? ts[i + 1] - ts[i] : 2).toFixed(4)}`);
      L.push(f(ts.length - 1));
      const odd = fs.readdirSync(fdir).filter(n => n.endsWith(".png")).filter(n => { const b = fs.readFileSync(`${fdir}/${n}`); return b.readUInt32BE(16) !== W * Z || b.readUInt32BE(20) !== H * Z; });
      if (odd.length) console.log(s, "크기가 다른 프레임", odd.length, "/", ts.length, odd.slice(0, 5).join(" ")); fs.writeFileSync(`${fdir}/list.ffconcat`, L.join("\n") + "\n");
      execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", `${fdir}/list.ffconcat`,
        "-vf", `scale=${W * Z}:${H * Z}:flags=lanczos:out_color_matrix=bt709,fps=30,format=yuv420p`, "-c:v", "libx264", "-crf", "20",
        // 색 정보를 붙여야 브라우저가 덱 배경색(CSS)과 같은 색으로 재생한다
        "-x264-params", "colorprim=bt709:transfer=iec61966-2-1:colormatrix=bt709", "-preset", "medium", "-movflags", "+faststart", `${OUT}/${s}.mp4`]);
      execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-i", `${fdir}/${String(ts.length - 1).padStart(5, "0")}.png`, "-q:v", "3", `${OUT}/${s}.jpg`]);
      fs.rmSync(fdir, { recursive: true, force: true });
    } else {
      const v = page.video(); await ctx.close();
      fs.renameSync(await v.path(), `${OUT}/${s}.webm`);
    }
    console.log(s, title, ((Date.now() - t0) / 1000).toFixed(1) + "s");
  }
  await browser.close();
})();
