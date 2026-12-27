"use strict";
const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");
const assert = require("node:assert/strict");
const puppeteer = require("puppeteer-core");
const {PGlite} = require("@electric-sql/pglite");
const {unzipSync} = require("fflate");
const db = require("./store.cjs");
const api = require("./server.cjs");
const token="local_preview_".repeat(4);
async function listen(server){
  await new Promise(r=>server.listen(0,"127.0.0.1",r));
  return "http://127.0.0.1:"+server.address().port;
}
async function main(){
  const root=path.resolve(__dirname,"../dist");
  const samples=path.resolve(process.argv[2]);
  const pg=new PGlite();
  const pool={query:(...a)=>pg.query(...a),connect:async()=>({...pool,release(){}})};
  await db.init(pool);
  let base;
  const web=http.createServer((req,res)=>{
    const file=path.resolve(root,"."+req.url);
    if (!file.startsWith(root+path.sep)||!fs.existsSync(file)){res.writeHead(404).end();return;}
    res.setHeader("Content-Type",({".js":"text/javascript",".html":"text/html",".mjs":"text/javascript",".css":"text/css",".wasm":"application/wasm"})[path.extname(file)]||"application/octet-stream");
    if(req.url==="/cloud.js") return res.end(fs.readFileSync(file,"utf8").replace(/https:\/\/[^"]+\/v1/,base+"/v1").replace('location.protocol !== "https:"','false'));
    fs.createReadStream(file).pipe(res);
  });
  const url=await listen(web);
  const server=api(pool,db.sha(token),url);
  base=await listen(server);
  const browser=await puppeteer.launch({executablePath:process.env.CHROME_PATH,headless:true,pipe:true,timeout:12000,
    userDataDir:process.env.TEST_PROFILE,
    defaultViewport:{width:390,height:844,isMobile:true,hasTouch:true},
    args:["--disable-gpu","--disable-dev-shm-usage","--autoplay-policy=no-user-gesture-required",
      ...(process.env.TEST_PROFILE ? ["--no-sandbox"] : [])]});
  const page=await browser.newPage();
  const shot=async(name)=>{if(process.env.SHOTS)await page.screenshot({path:path.join(process.env.SHOTS,name+".png"),fullPage:true});};
  try{
    page.on("dialog",d=>d.accept());
    page.on("pageerror",e=>console.error("Error:",e.message));
    page.on("console",m=>{if(m.type()==="error")console.log(m.text());});
    await page.goto(url+"/studio.html");
    await shot("login");
    await page.type("#password",token);
    await page.click("#login button");
    await page.waitForSelector("#workspace:not([hidden])");
    const idle=async()=>{
      await page.waitForFunction(()=>!busy);
      const error=await page.evaluate(()=>$("notice").classList.contains("error")?$("notice").textContent:"");
      assert.equal(error,"");
    };
    const input=await page.$("#files");
    await input.uploadFile(...["metal","metal2","plastic"].map(n=>path.join(samples,n+".jpg")));
    await idle();
    // A deterministic perturbation of the bottle exercises release gating
    // without relying on a particular fourth photograph being available.
    await page.evaluate(async()=>{
      await openSource(catalog.files.find(f=>f.name==="plastic.jpg"));
      const c=canvas.getContext("2d");c.fillStyle="#112233";c.fillRect(0,0,20,16);
      const dt=new DataTransfer();
      const jpeg=await new Promise(r=>canvas.toBlob(r,"image/jpeg",.89));
      dt.items.add(new File([jpeg],"bottle.jpg",{type:"image/jpeg"}));
      $("files").files=dt.files;$("files").dispatchEvent(new Event("change"));
    });
    await idle();
    await page.waitForSelector("#annotation:not([hidden])");
    assert.equal(await page.evaluate(()=>catalog.files.length),4);
    async function box(l,t,r,b,label){
      await page.click("#draw");
      await page.select("#category",String(label));
      const bounds=await page.evaluate(()=>{
        surface.scrollIntoView({block:"center"});
        const {x,y,width,height}=surface.getBoundingClientRect();
        return {x,y,width,height};
      });
      const where=(x,y)=>[bounds.x+x*bounds.width,bounds.y+y*bounds.height];
      await page.mouse.move(...where(l,t));await page.mouse.down();
      await page.mouse.move(...where(r,b),{steps:10});await page.mouse.up();
    }
    await box(.05,.08,.6,.9,0);
    await box(.4,.15,.92,.85,6);
    assert.equal(await page.evaluate(()=>boxes.length),2);
    await page.click("#objects .chip");
    await page.select("#category","1");
    assert.equal(await page.evaluate(()=>boxes[0].label),1);
    await page.click("#draft");await idle();
    await shot("annotate");
    assert.equal(await page.evaluate(()=>catalog.files.flatMap(f=>f.frames).length),1);
    await page.click("#suggest");await idle();
    await page.click("#undo");
    await page.click("#undo").catch(()=>{});
    await page.reload();
    await page.type("#password",token);await page.click("#login button");
    await page.waitForSelector("#library button");
    for (let i=1;i<=4;i++){
      await page.click("#library button:nth-child("+i+")");await idle();
      if(await page.evaluate(()=>boxes.length===2)){
        await page.click("#objects .danger");await page.click("#objects .danger");
      }
      const metal=await page.evaluate(()=>file.name.includes("metal"));
      // Local fixtures only. This exercises the pipeline, not an accuracy test.
      await box(.05,.06,.95,.94,metal?0:5);
      await page.click("#accept");await idle();
    }
    await page.click("#train-tab");await page.click("#train");await idle();
    console.log("Training",await page.evaluate(()=>catalog.models[0].metrics));
    await shot("trained");
    await page.waitForSelector("#versions article button",{timeout:3000});
    await page.click("#versions article button");await idle();
    const second=await browser.newPage();
    await second.goto(url+"/index.html");
    await second.waitForFunction(()=>SortCloud.weights && SortCloud.weights.length===8960);
    console.log("Second device",await second.$eval("#shared-model",n=>n.textContent));
    await second.close();await page.bringToFront();
    await page.click("#reset");await idle();
    await page.click("#issue-code");await idle();
    const code=await page.$eval("#colab-code",i=>i.value);
    assert.match(code,/^slc_/);
    assert.equal((await fetch(base+"/v1/colab/data",{headers:{Authorization:"Bearer "+code}})).status,200);
    const counts=[1,0,0,0,0,1,0];
    const graph=require("./test-graph.cjs")({train:counts,val:counts});
    const upload=await fetch(base+"/v1/colab/result",{method:"POST",body:graph.bytes,
      headers:{Authorization:"Bearer "+code,"X-SortLab-Report":JSON.stringify(graph.report)}});
    assert.equal(upload.status,200);
    await page.click("#refresh-yolo");await idle();
    await page.click("#detector-list .primary");await idle();
    const report=await page.evaluate(()=>catalog.detectors[0].review);
    assert.equal(report.frames,2);
    assert.equal(report.safe,false);
    await shot("colab-trial");
    // In-memory release fixture to test hot-swapping the WASM session without
    // exposing the test model or authorizing any release in production.
    const scanner=await browser.newPage();
    await scanner.goto(url+"/index.html");
    await scanner.evaluate(()=>{
      const c=document.createElement("canvas");c.width=400;c.height=320;
      const ctx=c.getContext("2d"),stream=c.captureStream(16);
      window.testCamera=stream;
      Object.defineProperty(navigator.mediaDevices,"getUserMedia",{value:async()=>stream});
      setInterval(()=>{ctx.fillStyle="#bbb";ctx.fillRect(0,0,400,320);ctx.fillStyle="#444";
        ctx.fillRect(Date.now()%230,90,150,110);},65);
    });
    await scanner.click("#camera");
    await scanner.waitForFunction(()=>active?.passes>0 && active?.session?.detectorInfo.version===0);
    if(process.env.YOLO_SMOKE_MODEL){
      const bytes=fs.readFileSync(process.env.YOLO_SMOKE_MODEL);
      await pg.query("UPDATE detectors SET model=$1,digest=$2 WHERE version=1",[bytes,db.sha(bytes)]);
    }
    await pg.exec("UPDATE detectors SET released=true; UPDATE studio SET detector=1");
    for(const wanted of [1,0]) {
      if(!wanted)await pg.exec("UPDATE studio SET detector=0");
      await scanner.evaluate(()=>syncSharedModel());
      await scanner.waitForFunction(v=>active?.session?.detectorInfo.version===v && !swapping,{},wanted);
      const passes=await scanner.evaluate(()=>active.passes);
      await scanner.waitForFunction(n=>active.passes>n && !video.paused && video.srcObject===window.testCamera,{},passes);
    }
    await scanner.close();await page.bringToFront();
    await page.click("#refresh-yolo");await idle();
    assert.equal(await page.evaluate(()=>catalog.detector),0);
    console.log("Colab exchange, browser evaluation, ONNX sync and fallback verified locally.");
    await page.click("#edit-tab");
    await page.evaluate(async()=>{
      const src=document.createElement("canvas");src.width=480;src.height=320;
      const ctx=src.getContext("2d"),stream=src.captureStream(24);
      const recorder=new MediaRecorder(stream,{mimeType:"video/webm"}),chunks=[];
      recorder.ondataavailable=e=>chunks.push(e.data);
      const done=new Promise(r=>recorder.onstop=r);
      recorder.start();
      for(let i=0;i<10;i++){ctx.drawImage(canvas,0,0,480,320);ctx.fillRect(0,0,i*5,10);await new Promise(r=>setTimeout(r,60));}
      recorder.stop();await done;
      const dt=new DataTransfer();dt.items.add(new File(chunks,"test.webm",{type:"video/webm"}));
      $("files").files=dt.files;$("files").dispatchEvent(new Event("change"));
    });
    await idle();await page.waitForFunction(()=>video.readyState>=2);
    await page.click("#capture");await idle();
    await box(.04,.04,.8,.91,6);await page.click("#draft");await idle();
    assert.equal(await page.evaluate(()=>file.frames.length),1);
    await page.click("#timeline button");await idle();
    const data=await fetch(base+"/v1/backup",{headers:{Authorization:"Bearer "+token}});
    const archive=unzipSync(new Uint8Array(await data.arrayBuffer()));
    const manifest=JSON.parse(Buffer.from(archive["manifest.json"]));
    assert.equal(manifest.frames.length,5);
    assert.equal(manifest.state.active,0);
    console.log("Photo and video annotation, approval, publishing, client sync, rollback and backup passed.");
  }catch(e){
    console.error(await page.evaluate(()=>document.getElementById("notice")?.textContent));
    await shot("failure");throw e;
  }finally{await browser.close();server.close();web.close();await pg.close();}
}
main().catch(e=>{console.error(e);process.exit(1);});
