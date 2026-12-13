'use strict'
// Isolated UI regression check. Run with node --test tests/test_desktop_preview.cjs and jsdom@26 on NODE_PATH.
const test=require('node:test')
const assert=require('node:assert/strict')
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm')
const {JSDOM}=require('jsdom')
const ui=path.resolve(process.env.VIDU_TEST_UI||path.join(__dirname,'../desktop/ui'))
const read=name=>fs.readFileSync(path.join(ui,name),'utf8')
const official=fs.readFileSync(path.join(__dirname,'../vidus3/assets/avatar_example_prompt.json'),'utf8').replace(/\r\n/g,'\n')
const example={image:'sample-avatar_example_image.png',audio:'sample-avatar_example_audio.wav',prompt:official,model:'avatar-mini',duration:3}
function workspace(t,language='zh'){
  const dom=new JSDOM(read('index.html'),{url:'https://vidu.test/',runScripts:'outside-only'})
  const w=dom.window
  t.after(()=>w.close())
  w.localStorage.language=language
  w.HTMLElement.prototype.scrollTo=()=>{}
  w.HTMLElement.prototype.scrollIntoView=()=>{}
  w.structuredClone=structuredClone
  const proto=w.HTMLMediaElement.prototype
  Object.defineProperty(proto,'paused',{get(){return !this._playing}})
  proto.pause=function(){if(this._playing){this._playing=false;this.dispatchEvent(new w.Event('pause'))}}
  proto.play=async function(){this._playing=true;this.dispatchEvent(new w.Event('play'))}
  const state={jobs:[],download:{},system:{}}
  const calls=[]
  w.fetch=async(url,options)=>{
    calls.push(url)
    const routes={'/api/example/avatar-mini':example,'/api/state':state,'/api/preflight':{width:576,height:1024,frames:73,segments:1}}
    assert.ok(Object.hasOwn(routes,url),'Unexpected request '+url)
    return {ok:true,json:async()=>structuredClone(routes[url])}
  }
  const run=code=>vm.runInContext(code,dom.getInternalVMContext())
  // Run normal layout and listeners, without the automatic model scan or poll timer.
  run(read('app.js').replace(/scan\(\)\.then\(\(\)=>poll\(\)\);setInterval\(poll,1400\)\s*$/,''))
  const el=id=>w.document.getElementById(id)
  const find=selector=>w.document.querySelector(selector)
  const job=async(status,fields={})=>{
    state.jobs=[{id:'abc',status,...fields}]
    await run('pollOnce()')
  }
  return {el,run,find,job,calls}
}
for(const language of ['zh','en'])test(language+' prompt, driver audio, frame preview, video and retry',async t=>{
  const {el,run,find,job,calls}=workspace(t,language)
  const zh=language==='zh'
  await run('sample()')
  assert.equal(el('prompt').value,official)
  assert.equal(find('#viewer h2').textContent,zh?'首帧预览':'First frame')
  assert.ok(find('#stage img'))
  assert.equal(find('#stage video'),null)
  await run('action(false)')
  assert.match(el('toast').textContent,/未提交|No job submitted/)
  el('shortMotion').click()
  assert.equal(el('info').textContent,'')
  assert.match(el('prompt').value,zh?/自然说话/:/speak naturally/)
  assert.equal(run('parseSegments().length'),1)
  assert.equal(run('payload().prompt'),el('prompt').value)
  assert.equal(run('payload().duration'),3)
  el('undo').click()
  assert.equal(el('prompt').value,official)
  await el('listenAudio').onclick()
  assert.equal(el('audio').paused,false)
  assert.match(el('listenAudio').textContent,/暂停|Pause/)
  el('audio').pause()
  assert.match(el('listenAudio').textContent,/试听|Listen/)
  run("lastJob={id:'abc',request:payload()}")
  await job('queued')
  assert.match(el('viewType').textContent,/排队|Queued/)
  await job('running')
  assert.match(el('viewType').textContent,/生成中|Generating/)
  await job('running',{frame:1})
  const still=find('#stage img')
  assert.match(still.src,/preview\?v=1/)
  assert.equal(el('listenAudio'),null)
  await job('running',{frame:1})
  assert.equal(find('#stage img'),still)
  await job('done',{available:true})
  assert.match(find('#stage video[controls]').src,/abc\/video$/)
  el('showSource').click()
  assert.ok(find('#stage img'))
  await el('listenAudio').onclick()
  el('showSource').click()
  await find('#stage video').play()
  assert.ok(el('audio').paused)
  const video=find('#stage video')
  video.onerror()
  assert.ok(find('#viewActions [data-path=outputs]'))
  el('retryPreview').click()
  assert.notEqual(video,find('#stage video'))
  assert.equal(el('retryPreview'),null)
  assert.ok(!calls.includes('/api/jobs'))
})
test('Changing the prompt while rendering clears stale frames. Cancellations restore the input.',async t=>{
  const {el,run,find,job}=workspace(t)
  await run('sample()')
  run("lastJob={id:'abc',request:payload()}")
  await job('running',{frame:2})
  el('shortMotion').click()
  await job('running',{frame:3})
  assert.match(find('#stage img').src,/api\/media/)
  el('undo').click()
  await job('cancelled')
  assert.equal(el('toast').textContent,'已取消')
  assert.ok(el('listenAudio'))
  run("restore({media:{image:'portrait.png'}})")
  assert.equal(el('listenAudio'),null)
  assert.match(el('viewActions').textContent,/添加驱动音频/)
})
test('Editing keeps a playable original, ordered image labels, comparison and return to output',t=>{
  const {run,el,find}=workspace(t)
  run("usePayload({model:'editing-mini',video:'original.mp4',references:['a.png','b.png'],prompt:'<Image1> <Image2>'})")
  assert.equal(el('shortMotion'),null)
  assert.match(el('promptHelp').textContent,/<Image1>.*<Image2>/)
  assert.match(find('#stage video[controls]').src,/original\.mp4$/)
  run("currentResult='abc';viewer()")
  el('showSource').click()
  assert.match(find('#stage video').src,/original\.mp4$/)
  el('pair').click()
  assert.ok(el('before')&&el('after'))
  el('wipe').click()
  assert.ok(el('split'))
  el('showSource').click()
  assert.match(find('#stage video').src,/abc\/video$/)
})
