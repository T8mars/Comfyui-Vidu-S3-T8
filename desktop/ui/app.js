'use strict'
const $ = id => document.getElementById(id)
const all = query => [...document.querySelectorAll(query)]
const en = localStorage.language === 'en'
const t = (zh, english) => en ? english : zh
const esc = value => String(value ?? '').replace(/[&<>"']/g, s=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[s]))
const icon = name => '<svg class="icon" aria-hidden="true"><use href="/ui/icons.svg#'+name+'"></use></svg>'
const gib = n => (n/1073741824).toFixed(2)+' GiB'
const framesText=n=>n==null?t('帧数待解码','Frame count available after decoding'):n+t(' 帧',' frames')
const url = id => '/api/media/'+encodeURIComponent(id)
const json = v => JSON.stringify(v)
const get = (key,otherwise) => {try{return JSON.parse(localStorage.getItem(key))??otherwise}catch{return otherwise}}
const models = ['editing-mini','avatar-mini','editing-pro','avatar-pro']
const opts = ['variant','duration','resolution','seed','placement','attention','text_device','precision','gpu','name','multi','debug','keep_audio','prompt']
const defaults=Object.fromEntries(opts.map(k=>[k,$(k).type==='checkbox'?false:$(k).value]))
let task=localStorage.task==='editing'?'editing':'avatar', page='create', mode='offline', media={}, events=[], segments=null
let state={jobs:[],download:{}}, sys, sysPrecision, currentResult, selected, lastJob, lastToast, undoList=[], lastRendered='', previewed='', apiBusy=false, audioMax=0, scanId=0, pathsDirty=false
const pendingUploads=new Map()
const eventSlotKeys=new WeakMap()
const jobActions=new Set()
let historyIntent=0, downloadIntent=0
let leavingLive=false, openingLive=false, needsLiveIdle=false, stoppingJob=null
const avatar=()=>task==='avatar'
const shortMotion=t('看着镜头自然说话，偶尔眨眼，结尾微笑。','Look at the camera, speak naturally, blink occasionally and finish with a smile.')
const model=()=>task+'-'+$('variant').value
const values=()=>Object.fromEntries(opts.map(k=>[k,$(k).type==='checkbox'?$(k).checked:$(k).value]))
const draft=()=>({...values(),media,events,segments})
function save(){localStorage.setItem('draft.'+task,json(draft()));localStorage.task=task}
function before(){undoList.push(json(draft()));if(undoList.length>35)undoList.shift()}
function toast(message,timeout=4500){
  clearTimeout(lastToast);$('toast').textContent=String(message);$('toast').hidden=false
  lastToast=setTimeout(()=>$('toast').hidden=true,timeout)
}
function dialog(title,html){$('modalTitle').textContent=title;$('modalBody').innerHTML=html;if(!$('modal').open)$('modal').showModal()}
function confirmAction(title,description,ok,go){
  dialog(title,'<p>'+esc(description)+'</p><div class="line actions"><button class="primary" id="yes">'+esc(ok)+'</button><button id="no">'+t('取消','Cancel')+'</button></div>')
  $('no').onclick=()=>$('modal').close();$('yes').onclick=()=>{$('modal').close();go()}
}
async function api(path,body,method){
  const form=body instanceof FormData
  const response=await fetch('/api/'+path,{method:method||(body===undefined?'GET':'POST'),headers:form?{}:{'Content-Type':'application/json'},body:form?body:json(body)})
  const data=await response.json().catch(()=>({detail:'HTTP '+response.status}))
  if(!response.ok)throw new Error(Array.isArray(data.detail)?data.detail.map(x=>x.loc.slice(1).join('.')+' '+x.msg).join('\n'):data.detail)
  return data
}
const post=(path,body={})=>api(path,body,'POST')
window.onunhandledrejection=e=>{e.preventDefault();toast(e.reason?.message||e.reason,8000)}
window.addEventListener('vidu-draft-save-failed',()=>{
  toast(t('草稿未能写入磁盘，请检查存储空间和目录权限','Could not save the draft. Check disk space and folder permissions.'),8000)
})
function localize(){
  document.documentElement.lang=t('zh-CN','en');$('language').textContent=t('EN','中')
  for(const el of all('[data-t]'))el.textContent=t(...el.dataset.t.split('|'))
  for(const el of all('[data-icon]'))el.insertAdjacentHTML('afterbegin',icon(el.dataset.icon))
  $('filter').setAttribute('aria-label',t('任务筛选','Filter jobs'))
  $('downloadPrecision').setAttribute('aria-label',t('模型下载精度','Model download precision'))
  $('transferProgress').setAttribute('aria-label',t('模型准备进度','Model transfer progress'))
  $('updateProgress').setAttribute('aria-label',t('应用更新进度','Application update progress'))
  $('language').onclick=()=>{
    if(mode==='live')return toast(t('请先退出实时会话','Exit the live session first'))
    save();localStorage.language=t('en','zh');location.reload()
  }
  $('dismiss').onclick=()=>$('modal').close()
}
function skin(value){
  document.documentElement.dataset.skin=value
  localStorage.skin=value
  all('[data-theme]').forEach(b=>b.classList.toggle('on',value===b.dataset.theme))
}
function navigate(to){
  if(mode==='live' && to!=='create' && $('live').querySelector('iframe')){toast(t('请先退出实时会话','Exit the live session first'));return}
  if(page!==to){
    historyIntent++;downloadIntent++
    for(const media of $(page).querySelectorAll('video,audio'))media.pause()
  }
  page=to;all('.page').forEach(p=>p.hidden=p.id!==to)
  for(const b of all('nav button')){
    const current=b.dataset.page===to
    b.classList.toggle('on',current)
    if(current)b.setAttribute('aria-current','page')
    else b.removeAttribute('aria-current')
  }
  if(to==='jobs')renderJobs(true)
  if(to==='settings'||to==='models')scan()
  dock();document.querySelector('main').scrollTo(0,0)
}
const downloadFormat=()=>['int4','int6'].includes($('precision').value)?'quantized':$('precision').value
function precisionOptions(){
  const allowed=$('variant').value==='mini'&&!$('multi').checked
  const field=$('precision')
  for(const opt of field.options)if(['int6','int4'].includes(opt.value))opt.disabled=!allowed
  if(!field.value||(!allowed&&['int6','int4'].includes(field.value)))field.value='quantized'
  const mixed=field.value==='int4'||field.value==='int6'
  field.querySelector('[value="quantized"]').textContent=$('variant').value==='mini'?'INT8':'W4A8'
  $('precisionInfo').textContent=mixed?t('使用现有 INT8 权重，加载时压缩 Mini 中间层。每次加载需额外时间，可能影响面部细节。','Uses existing INT8 weights. Compacting Mini MLPs takes extra time and may affect facial detail.'):
    $('placement').value==='compat'?t('使用旧版分层策略，关闭 Mini 条件复用。','Uses legacy placement and disables Mini condition reuse.'):
    $('placement').value==='stream'?t('按需加载权重，适合显存紧张时使用。','Load weights on demand when GPU memory is limited.'):
    $('placement').value==='resident'?t('全部权重常驻，需要足够显存。','Keeps the full model in VRAM.'):
    t('根据可用显存分配权重。单卡 Mini 优先保留视频分支。','Adapts to available VRAM. Single-GPU Mini prioritizes video layers.')
}
function restore(d){
  pendingUploads.clear()
  const settings={...defaults,...(avatar()?{}:{duration:''}),...d}
  media=d.media||{};events=d.events||[];segments=d.segments||null
  for(const k of opts){
    const el=$(k)
    if(el.type==='checkbox')el.checked=Boolean(settings[k])
    else if(k==='gpu' && ![...el.options].some(o=>o.value==settings[k])){el.add(new Option('GPU '+settings[k],settings[k]));el.value=settings[k]}
    else el.value=settings[k]??''
  }
  currentResult=null;previewed='';$('info').textContent=''
  $('duration').min=avatar()?'1':'0.01';$('duration').step=avatar()?'.5':'any';$('duration').placeholder=t('完整视频','Full video')
  $('promptTitle').innerHTML=icon('text-align-start')+(avatar()?t('动作提示词','Motion prompt'):t('编辑提示词','Edit prompt'))
  $('prompt').placeholder=avatar()?shortMotion:t('例如，将人物换成 <Image1>，背景替换为 <Image2>…','Replace the person with <Image1> and the background with <Image2>…')
  const help=$('promptHelp')
  help.classList.toggle('right',avatar())
  if(avatar()){
    help.innerHTML='<span>'+t('一句话即可，也可按时间分段','Plain text or timed segments')+'</span><button class="quiet" id="shortMotion">'+t('填入一句话示例','Use a short prompt')+'</button>'
    $('shortMotion').onclick=()=>{
      if(!segments&&$('prompt').value===shortMotion)return
      applyPrompt(shortMotion)
      toast(t('已填入示例，可点撤销恢复原提示词','Short prompt applied. Undo restores the previous prompt.'))
    }
  }else help.textContent=t('按顺序引用 <Image1> 和 <Image2>','Reference <Image1> and <Image2> in order')
  all('[data-task]').forEach(b=>{
    const chosen=b.dataset.task===task
    b.classList.toggle('on',chosen);b.setAttribute('aria-pressed',String(chosen))
  })
  all('.avatarOnly').forEach(el=>el.hidden=!avatar());all('.editOnly').forEach(el=>el.hidden=avatar())
  $('timelinePanel').open=Boolean(segments||events.length)
  precisionOptions();renderMedia();timeline();viewer();count();dock();save()
}
function switchTask(next){
  if(next===task)return
  if(mode==='live'){toast(t('请先退出实时会话','Exit live mode first'));return}
  save();task=next;undoList=[];restore(get('draft.'+task,{}))
}
function payload(){
  const v=values(),variant=v.variant;delete v.variant
  for(const k of ['gpu','seed'])v[k]=Number(v[k])
  v.duration=v.duration===''?null:Number(v.duration)
  return {...v,model:task+'-'+variant,...(avatar()?{image:media.image||null,audio:media.audio||null,events,keep_audio:false}:{video:media.video||null,references:[media.ref1,media.ref2].filter(Boolean)})}
}
function usePayload(p){
  const [next,variant]=p.model.split('-')
  if(next!==task){save();task=next;undoList=[]}else before()
  const m={image:p.image,audio:p.audio,video:p.video,ref1:p.references?.[0],ref2:p.references?.[1]}
  restore({...p,variant,media:m});navigate('create')
}
async function sample(){
  const initial=json([task,draft()])
  const p=await api('example/'+model())
  if(initial!==json([task,draft()])||mode!=='offline'||page!=='create')return
  const apply=()=>{
    usePayload({...values(),...p})
    toast(avatar()?t('已载入官方分段示例，当前只用前 3 秒。可改用一句话描述动作。','Only the first 3 seconds of the sample script are used. You can also describe the motion in one sentence.'):t('已载入 3 秒编辑示例','Loaded a 3-second editing example'))
  }
  if(Object.values(media).some(Boolean)||$('prompt').value||events.length)confirmAction(t('载入示例','Load example'),t('将替换当前素材和提示词，可以撤销。','The example will replace this draft. You can undo it.'),t('载入','Load'),apply)
  else apply()
}
const titleFor=k=>({image:t('人物首帧','First frame'),audio:t('驱动音频','Speech audio'),video:t('源视频','Source video'),ref1:'Image1',ref2:'Image2'})[k]||'Image'+(Number(k.split('-')[2])+1)
function idFor(k){if(k.startsWith('ev-')){const [,i,j]=k.split('-');return events[i]?.images[j]}return media[k]}
const mediaKind=k=>k==='audio'?'audio':k==='video'?'video':'image'
function uploadKey(k){
  if(!k.startsWith('ev-'))return k
  const [,i,j]=k.split('-'),event=events[i]
  if(!eventSlotKeys.has(event))eventSlotKeys.set(event,[Symbol(),Symbol(),Symbol()])
  return eventSlotKeys.get(event)[j]
}
function slot(k){
  const id=idFor(k),kind=mediaKind(k),audio=kind==='audio',video=kind==='video'
  const info=audio?'WAV · MP3 · FLAC':video?'MP4 · MOV · WEBM':k==='image'?'PNG · JPG · WEBP':t('可选','Optional')
  const label=id?(id.startsWith('sample-')?t('官方示例','Example'):localStorage.getItem('file.'+id)||id):info
  const content=id&&kind==='image'?'<img draggable="false" src="'+url(id)+'" alt="">':icon(audio?'audio-lines':video?'video':'image-plus')
  return '<div class="slot"><label class="upload" data-drop="'+k+'">'+content+'<strong>'+titleFor(k)+'</strong><small title="'+esc(label)+'">'+esc(label)+'</small><input type="file" aria-label="'+titleFor(k)+'" data-file="'+k+'" accept="'+kind+'/*"></label>'+(id?'<button class="square" data-clear="'+k+'" aria-label="Remove '+titleFor(k)+'">'+icon('x')+'</button>':'')+'</div>'
}
function assign(k,id){
  pendingUploads.delete(uploadKey(k))
  before()
  if(k.startsWith('ev-')){
    const [,i,j]=k.split('-'),a=events[i].images
    if(!id)a.splice(Number(j),1);else a[Math.min(j,a.length)]=id
    timeline()
  }else{
    media[k]=id
    if(!media.ref1&&media.ref2){media.ref1=media.ref2;media.ref2=null;toast(t('参考图已移至 Image1，请核对提示词','Moved to Image1. Check your prompt.'))}
    currentResult=null;renderMedia();viewer()
  }
  $('info').textContent=''
  save()
}
async function upload(k,f){
  if(!f)return
  const [,index,slotIndex]=k.split('-'),event=k.startsWith('ev-')?events[index]:null
  const images=json(event?.images)
  const data=new FormData()
  data.append('file',f);data.append('kind',mediaKind(k))
  const key=uploadKey(k),ticket=Symbol()
  pendingUploads.set(key,ticket)
  try{
    const result=await post('media',data)
    if(pendingUploads.get(key)!==ticket)return
    const currentIndex=event?events.indexOf(event):-1
    if(event&&(currentIndex<0||images!==json(event.images)))return
    localStorage.setItem('file.'+result.id,result.name)
    assign(event?'ev-'+currentIndex+'-'+slotIndex:k,result.id)
  }catch(e){
    if(pendingUploads.get(key)===ticket)toast(e.message,8000)
  }finally{
    if(pendingUploads.get(key)===ticket)pendingUploads.delete(key)
  }
}
function renderMedia(){
  audioMax=0
  $('media').innerHTML=avatar()?'<div class="mediaPair">'+slot('image')+slot('audio')+'</div>'+(media.audio?'<audio controls id="audio" src="'+url(media.audio)+'"></audio><div id="audioHint" class="line fine"></div>':''):
    slot('video')+'<div class="line field"><span class="fine">'+t('有序参考图 · 最多两张','Ordered references · 2 max')+'</span><button id="swap" class="quiet">'+icon('arrow-left-right')+t('交换顺序','Swap')+'</button></div><div class="mediaPair">'+slot('ref1')+slot('ref2')+'</div>'
  if($('swap'))$('swap').onclick=()=>{
    if(!media.ref1||!media.ref2)return toast(t('请先提供两张图','Add two images first'))
    pendingUploads.delete('ref1');pendingUploads.delete('ref2')
    before();[media.ref1,media.ref2]=[media.ref2,media.ref1];$('info').textContent='';renderMedia();save();toast(t('顺序已交换，请核对提示词中的引用','Order changed. Check the prompt labels.'))
  }
  const audio=$('audio')
  if(audio){
    audio.onloadedmetadata=()=>{
      const hint=$('audioHint')
      if($('audio')!==audio||!hint)return
      audioMax=Number.isFinite(audio.duration)?Math.floor(audio.duration*2)/2:0
      hint.innerHTML=audioMax>=1?'<span>'+t('音频可用 ','Available ')+audioMax+' s</span><button class="quiet" id="fit">'+t('匹配音频时长','Use duration')+'</button>':
        '<span class="warn">'+t('驱动音频至少需要 1 秒','Speech audio must be at least 1 second')+'</span>'
      if($('fit'))$('fit').onclick=()=>{before();$('duration').value=audioMax;$('info').textContent='';timeline();save()}
    }
    audio.ontimeupdate=()=>{if($('scrub'))$('scrub').value=audio.currentTime}
    audio.onplay=()=>{
      if($('audio')!==audio)return
      $('stage').querySelector('video')?.pause()
      listenLabel()
    }
    audio.onpause=audio.onended=listenLabel
  }
}
function count(){$('promptCount').textContent=$('prompt').value.length.toLocaleString()}
function empty(title,subtitle,action=''){
  return '<div class="empty">'+icon('clapperboard')+'<strong>'+esc(title)+'</strong><span>'+esc(subtitle)+'</span>'+action+'</div>'
}
function listenLabel(){
  const audio=$('audio'),button=$('listenAudio')
  if(!audio||!button)return
  button.innerHTML=audio.paused?icon('play')+t('试听驱动音频','Listen to audio'):icon('audio-lines')+t('暂停试听','Pause audio')
}
function previewTitle(title,tag){
  document.querySelector('#viewer h2').innerHTML=icon('monitor-play')+esc(title)
  $('viewType').textContent=tag
}
function viewer(showInput=false){
  previewed=''
  const stage=$('stage'),source=avatar()?media.image:media.video
  const result=currentResult&&!showInput
  let html='',actions=''
  if(result){
    previewTitle(t('成片预览','Video preview'),t('成片','Result'))
    html='<video playsinline controls preload="metadata" src="/api/result/'+currentResult+'/video"></video>'
  }else if(source){
    if(avatar()){
      previewTitle(t('首帧预览','First frame'),t('静态图片','Still image'))
      html='<img src="'+url(source)+'" alt="'+t('人物首帧','Portrait')+'">'
      if(!currentResult)actions='<span class="fine">'+(media.audio?t('生成完成后，可在这里播放视频。','Play the video here once generation finishes.'):t('添加驱动音频后即可生成视频。','Add speech audio to generate a video.'))+'</span>'
      if(media.audio)actions+='<button class="quiet" id="listenAudio"></button>'
    }else{
      previewTitle(t('原片预览','Source video'),t('原片','Original'))
      html='<video controls playsinline src="'+url(source)+'"></video>'
      if(!currentResult)actions='<span class="fine">'+($('keep_audio').checked?t('视频编辑 · 保留原声','Editing · Original audio'):t('视频编辑 · 默认静音','Editing · Muted'))+'</span><span class="fine">MP4　·　24 FPS</span>'
    }
  }else{
    previewTitle(t('素材预览','Input preview'),t('待输入','Empty'))
    html=empty(t('在这里预览素材','Preview your inputs'),avatar()?t('拖入首帧和音频，或从官方示例开始','Drop a portrait and audio or try an example'):t('拖入一段视频，或从官方示例开始','Drop a video or try an example'),'<button id="try">'+icon('play')+t('试用示例','Try example')+'</button>')
  }
  if(currentResult){
    if(source)actions+='<button class="quiet" id="showSource">'+(showInput?t('返回成片','Back to result'):avatar()?t('查看首帧','View first frame'):t('查看原始素材','View input'))+'</button>'
    if(!avatar()&&source)actions+='<button id="pair" class="quiet">'+t('并排对比','Side by side')+'</button><button id="wipe" class="quiet">'+t('滑动对比','Wipe')+'</button>'
    actions+='<button class="quiet" data-path="outputs">'+icon('folder-open')+t('输出目录','Outputs')+'</button>'
  }
  stage.innerHTML=html;$('viewActions').innerHTML=actions
  if($('try'))$('try').onclick=sample
  if($('listenAudio')){
    listenLabel()
    $('listenAudio').onclick=async()=>{
      const audio=$('audio')
      if(!audio)return
      if(!audio.paused)return audio.pause()
      try{await audio.play()}catch(e){if(e.name!=='AbortError')toast(t('音频无法播放，请检查驱动音频','Could not play the audio. Check your audio file.'))}
    }
  }
  const player=stage.querySelector('video')
  if(player){
    player.onplay=()=>$('audio')?.pause()
    player.onerror=()=>{
      if(!stage.contains(player)||$('retryPreview'))return
      $('viewActions').insertAdjacentHTML('afterbegin','<span class="warn">'+t('视频加载失败','Video failed to load')+'</span><button class="quiet" id="retryPreview">'+t('重新加载','Retry')+'</button>')
      $('retryPreview').onclick=()=>viewer(showInput)
    }
  }
  if($('showSource'))$('showSource').onclick=()=>viewer(!showInput)
  if($('pair')){$('pair').onclick=()=>compare(false);$('wipe').onclick=()=>compare(true)}
}
function previewJob(job){
  const key=job.id+'-'+(job.frame||0)
  const tag=job.status==='queued'&&state.paused?labels.paused:labels[job.status]
  if(previewed!==key){
    if(job.frame){
      $('stage').innerHTML='<img alt="'+t('生成中的画面','Frame in progress')+'" src="/api/result/'+job.id+'/preview?v='+job.frame+'">'
      $('viewActions').innerHTML='<span class="fine">'+t('当前为生成中的静态画面，完成后可播放视频。','This is a still frame. The video will be playable when ready.')+'</span>'
      previewTitle(t('生成预览','Frame preview'),tag)
    }else{
      if(previewed)viewer()
      const hint=$('viewActions').querySelector('.fine')
      if(hint)hint.textContent=t('任务完成后会自动显示播放器。','The player will appear when the job finishes.')
    }
    previewed=key
  }
  $('viewType').textContent=tag
}
function compare(wipe){
  const videos='<video id="before" muted playsinline src="'+url(media.video)+'"></video><video id="after" '+(wipe?'':'controls')+' playsinline src="/api/result/'+currentResult+'/video"></video>'
  $('stage').innerHTML=wipe?
    '<div class="comparison wipe"><div class="wipeFrame">'+videos+
    '<div class="splitLine" aria-hidden="true"><span>‹ ›</span></div><input type="range" id="split" value="50" aria-label="'+t('拖动对比原片和成片','Compare input and result')+'"></div>'+
    '<div class="compareTools"><button id="togglePlayback">'+t('播放','Play')+'</button><input id="seek" aria-label="'+t('播放进度','Playback position')+'" type="range" min="0" step="0.01" value="0"><output id="clock"></output></div></div>':
    '<div class="comparison">'+videos+'</div>'
  const a=$('before'),b=$('after')
  if(wipe){
    const panel=b.closest('.comparison'),toggle=$('togglePlayback'),seek=$('seek'),clock=$('clock')
    $('split').oninput=e=>panel.style.setProperty('--split',e.target.value+'%')
    const position=()=>{
      seek.value=b.currentTime
      clock.textContent=b.currentTime.toFixed(1)+' / '+(b.duration||0).toFixed(1)+' s'
    }
    const size=()=>{
      panel.style.setProperty('--ratio',b.videoWidth/b.videoHeight)
      seek.max=b.duration
      position()
    }
    b.addEventListener('loadedmetadata',size)
    if(b.readyState)size()
    b.addEventListener('timeupdate',position)
    b.addEventListener('play',()=>toggle.textContent=t('暂停','Pause'))
    b.addEventListener('pause',()=>toggle.textContent=t('播放','Play'))
    toggle.onclick=()=>b.paused?b.play().catch(e=>toast(e.message)):b.pause()
    seek.oninput=()=>{b.currentTime=Number(seek.value);align()}
  }
  const align=()=>{
    if(!a.readyState||!Number.isFinite(a.duration))return
    const time=Math.min(b.currentTime,a.duration)
    if(Math.abs(a.currentTime-time)>.09)a.currentTime=time
    if(time>=a.duration)a.pause()
    else if(!b.paused&&a.paused)a.play().catch(()=>{})
  }
  a.onloadedmetadata=align;b.onplay=align;b.onpause=()=>a.pause()
  b.onwaiting=()=>a.pause();b.onplaying=align
  b.onseeked=b.ontimeupdate=align
  b.onratechange=()=>a.playbackRate=b.playbackRate
  previewTitle(t('视频对比','Video comparison'),t('原片 / 成片','Before / After'))
  $('showSource').textContent=t('返回成片','Back to result')
  $('showSource').onclick=()=>viewer()
}
function applyPrompt(text){
  before();segments=null;$('prompt').value=text
  timeline();sync()
}
function templates(){
  const list=avatar()?[
    ['自然讲述','Calm delivery','The speaker looks into the camera and speaks naturally, with subtle eyebrow movement and a small nod. The camera stays steady.'],
    ['微笑挥手','Friendly hello','The person smiles warmly at the viewer and raises one hand in a gentle wave, then lowers it naturally.'],
    ['展示物品','Present an object','The presenter lifts the object from <Image1> to chest level, turns it slowly and smiles at the camera.']
  ]:[
    ['替换主体','Change subject','Replace the main subject with the person in <Image1>. Keep the original motion, lighting and camera trajectory.'],
    ['替换场景','Change setting','Place the subject in the setting shown in <Image1>, matching shadows and perspective. Preserve the original movement.'],
    ['主体与环境','Subject and setting','Use <Image1> as the subject and <Image2> as the background. Preserve motion and framing throughout the clip.']
  ]
  dialog(t('提示模板','Templates'),list.map(([zh,english,p],i)=>'<button class="template" data-template="'+i+'"><strong>'+t(zh,english)+'</strong><br>'+esc(p)+'</button>').join(''))
  all('[data-template]').forEach(b=>b.onclick=()=>{applyPrompt(list[b.dataset.template][2]);$('modal').close()})
}
function sync(){
  if(segments)$('prompt').value=json(segments)
  $('info').textContent='';count();save()
}
const snap=n=>Math.max(0,Math.round(n*2)/2)
function parseSegments(){
  const txt=$('prompt').value.trim()
  const duration=Number($('duration').value)||3
  if(!txt.startsWith('{')&&!txt.startsWith('['))return [{start:0,end:duration,prompt:txt}]
  const x=JSON.parse(txt)
  if(!Array.isArray(x)&&!x.time_range&&!['start','end','prompt'].every(k=>k in x))return [{start:0,end:duration,prompt:txt}]
  let previousEnd=0
  const rows=(Array.isArray(x)?x:[x]).map(v=>{
    let start,end,prompt
    if(Array.isArray(v)&&v.length===3)[start,end,prompt]=v
    else if(['start','end','prompt'].every(k=>k in v))({start,end,prompt}=v)
    else{
      const {time_range,...fields}=v
      start=time_range[0];end=time_range[1]
      prompt=Object.keys(fields).length===1&&'prompt' in fields?fields.prompt:json(fields)
    }
    if(start==null||end==null||typeof prompt!=='string')throw Error('Invalid segment')
    start=Number(start);end=Number(end)
    if(!Number.isFinite(start)||!Number.isFinite(end)||start<previousEnd||end<=start)throw Error('Invalid segment times')
    previousEnd=end
    return {start,end,prompt}
  })
  if(!rows.length)throw Error('Empty timeline')
  return rows
}
let waveKey, waveData
async function waveform(){
  const canvas=$('wave')
  if(!canvas||!media.audio)return
  const key=media.audio
  if(key!==waveKey){
    const ctx=new AudioContext()
    try{
      const limit=96*1024*1024
      const response=await fetch(url(key))
      if(!response.ok||Number(response.headers.get('Content-Length'))>limit){
        await response.body?.cancel()
        return
      }
      const bytes=await response.arrayBuffer()
      if(bytes.byteLength>limit||media.audio!==key)return
      const buffer=await ctx.decodeAudioData(bytes)
      if(media.audio!==key)return
      const a=buffer.getChannelData(0),n=Math.max(1,Math.floor(a.length/400))
      waveData=Array.from({length:400},(_,i)=>{let peak=0;for(let j=i*n;j<(i+1)*n;j+=8)peak=Math.max(peak,Math.abs(a[j]||0));return peak})
      waveKey=key
    }catch{return}finally{ctx.close()}
  }
  if($('wave')!==canvas||media.audio!==key)return
  const c=canvas.getContext('2d');c.clearRect(0,0,canvas.width,canvas.height);c.fillStyle=getComputedStyle(document.documentElement).getPropertyValue('--pink')
  waveData?.forEach((v,i)=>c.fillRect(i*2,23-v*21,1.6,Math.max(2,v*42)))
}
function timeline(){
  const duration=Number($('duration').value)||3
  const playhead=Math.min(duration,Number($('scrub')?.value||0))
  $('toTimeline').innerHTML=icon('list-video')+(segments?t('添加动作','Add segment'):t('编辑分段','Edit segments'))
  $('prompt').readOnly=Boolean(segments)
  if(!avatar()){$('timeline').innerHTML=$('events').innerHTML='';return}
  const rail=(list,type)=>'<div class="rail">'+list.map((e,i)=>e.start<duration?'<button data-move="'+type+i+'" aria-label="'+e.start+'s" style="left:'+100*e.start/duration+'%;width:'+100*(Math.min(duration,e.end??list[i+1]?.start??duration)-e.start)/duration+'%">'+(type==='e'?(e.images.length?t('图','Ref ')+e.images.length:t('清空','Clear')):i+1)+'</button>':'').join('')+'</div>'
  $('timeline').innerHTML='<div class="track"><canvas width="800" height="48" id="wave"></canvas><input id="scrub" aria-label="Seek" type="range" min="0" max="'+duration+'" step=".5" value="'+playhead+'"></div>'+rail(segments||[],'s')+rail(events,'e')+
  (segments?'<div class="line fine"><span>'+segments.length+t(' 段动作',' segments')+'</span><button class="quiet" id="asJson">'+t('编辑 JSON','Edit JSON')+'</button></div>'+segments.map((s,i)=>'<div class="segment" id="s'+i+'"><div class="row">'+(i+1)+'<input aria-label="Start" type="number" data-time="s'+i+'" min="0" step=".5" value="'+Number(s.start)+'">–<input aria-label="End" type="number" data-end="'+i+'" min=".5" step=".5" value="'+Number(s.end)+'"> s<button class="square" data-remove="s'+i+'">'+icon('trash-2')+'</button></div><textarea rows="3" aria-label="Prompt" data-segment="'+i+'">'+esc(s.prompt)+'</textarea></div>').join(''):'')
  $('events').innerHTML=events.map((e,i)=>'<div class="event" id="e'+i+'"><div class="row"><input aria-label="Change time" type="number" data-time="e'+i+'" min="0" step=".5" value="'+Number(e.start)+'"> s<span class="fine">'+(e.start>=duration?t('超出时长','Outside clip'):e.images.length?t('替换为','Replace with'):t('清空参考图','Clear references'))+'</span><button class="square" data-remove="e'+i+'">'+icon('trash-2')+'</button></div><div class="refs">'+[0,1,2].map(j=>slot('ev-'+i+'-'+j)).join('')+'</div></div>').join('')
  if($('asJson'))$('asJson').onclick=()=>{before();segments=null;timeline();save();$('prompt').focus()}
  $('scrub').oninput=e=>{if($('audio'))$('audio').currentTime=Number(e.target.value)}
  if($('timelinePanel').open)waveform()
  for(const b of all('[data-move]')){
    b.onclick=e=>{if(e.detail===0)focusTimeline(b.dataset.move)}
    b.onpointerdown=e=>{
    e.preventDefault();const r=b.parentElement.getBoundingClientRect(),x=e.clientX
    const id=b.dataset.move,idx=Number(id.slice(1)),list=id[0]==='e'?events:segments,start=list[idx].start
    b.setPointerCapture(e.pointerId)
    b.onpointermove=m=>b.style.transform='translateX('+(m.clientX-x)+'px)'
    const reset=()=>{b.onpointermove=null;b.style.transform=''}
    b.onpointercancel=reset
    b.onpointerup=m=>{
      reset()
      if(Math.abs(m.clientX-x)<4){focusTimeline(id);return}
      changeTime(id,Math.min(duration-.5,start+(m.clientX-x)*duration/r.width))
    }
    }
  }
}
function focusTimeline(id){
  const group=$(id)
  group?.scrollIntoView({block:'center'})
  group?.querySelector('[data-time]')?.focus({preventScroll:true})
}
function changeTime(id,n){
  const i=Number(id.slice(1)),list=id[0]==='e'?events:segments
  const start=snap(n)
  if(!Number.isFinite(n)||(list===events&&events.some((e,j)=>i!==j&&e.start===start))||
    (list===segments&&(start>=list[i].end||start<(i?list[i-1].start+.5:0)||(!i&&start!==0)))){
    toast(t('该时间会造成重复或无效的分段','This time would duplicate an event or create an invalid segment'))
    return timeline()
  }
  before()
  list[i].start=start
  if(list===segments&&i>0)segments[i-1].end=list[i].start
  events.sort((a,b)=>a.start-b.start);sync();timeline()
}
function addSegment(){
  if(!segments){
    try{const parsed=parseSegments();before();segments=parsed}
    catch{return toast(t('请检查提示 JSON','Check timeline JSON'))}
  }
  else{
    const end=segments.at(-1)?.end||0,span=Number($('duration').value)
    if(end>=span&&segments.length){
      const last=segments.at(-1)
      if(last.end-last.start<1)return toast(t('请先延长时长','Extend duration first'))
      before()
      last.end=snap((last.start+end)/2);segments.push({start:last.end,end,prompt:''})
    }else{before();segments.push({start:end,end:span,prompt:''})}
  }
  sync();timeline()
}
function addEvent(){
  let at=snap(Number($('scrub').value))
  while(events.some(e=>e.start===at))at+=.5
  if(at>=Number($('duration').value))return toast(t('请延长时长或移动时间指针','Extend the duration or move the playhead'))
  before();events.push({start:at,images:[]});events.sort((a,b)=>a.start-b.start);timeline();sync()
}

const labels={
  running:t('生成中','Generating'),queued:t('排队中','Queued'),cancelled:t('已取消','Canceled'),stopping:t('正在停止','Stopping'),interrupted:t('意外中断','Interrupted'),done:t('已完成','Done'),failed:t('失败','Failed'),prepare_inputs:t('准备输入','Preparing inputs'),preflight:t('预检','Checking'),text:t('文本编码','Encoding text'),encode_pixels:t('图像编码','Encoding pixels'),backbone:t('主干生成','Backbone'),refiner_decode_feedback:t('精修与解码','Refining and decoding'),save:t('保存视频','Saving video'),paused:t('已暂停','Paused'),download:t('下载中','Downloading'),verify:t('校验中','Verifying'),retry:t('正在重试','Retrying')
}
labels.retry_stream=t('显存不足，改用逐层加载重试','Low VRAM. Retrying with layer streaming')
labels.quantize=t('压缩 Mini 权重','Packing Mini weights')
labels.copy=t('正在从本地缓存复制','Copying from local cache')
labels.waiting=t('等待文件可用','Waiting for file')
const active=j=>['running','stopping','queued'].includes(j.status)
const findModel=()=>sysPrecision===downloadFormat()?sys?.models?.find(x=>x.model===model()):undefined
const mbFree=g=>(g.free/1024).toFixed(1)+' / '+(g.total/1024).toFixed(1)+' GiB'
const stamp=j=>new Date(j.created*1000).toLocaleString(t('zh-CN','en-US'),{hour12:false})
function dock(){
  const j=state.jobs.find(j=>j.id===state.current),d=state.download,m=findModel()
  const isCreate=page==='create'&&mode==='offline'
  $('jobCount').hidden=!state.jobs.some(active);$('jobCount').textContent=state.jobs.filter(active).length
  const stopping=j&&(j.status==='stopping'||j.id===stoppingJob)
  $('stop').hidden=!j||!active(j);$('stop').disabled=Boolean(stopping)
  $('stop').innerHTML=icon('square')+(stopping?t('正在停止','Stopping'):t('停止','Stop'))
  $('check').hidden=!isCreate
  $('generate').disabled=apiBusy||leavingLive||openingLive
  $('generate').innerHTML=icon(isCreate?'sparkles':'arrow-left')+(isCreate?(j||state.paused?t('加入队列','Queue job'):t('生成视频','Generate')):(mode==='live'?(leavingLive?t('正在退出实时','Exiting live'):t('退出实时','Exit live')):t('返回创作','Create')))
  let title=state.paused?t('队列已暂停','Queue paused'):t('离线工作区','Offline'),msg=m?.ready?t('权重齐全','Files available'):t('模型待准备，可先预检素材','Model files needed. You can check inputs now.'),progress=null
  if(mode==='live'){title=t('实时互动','Live');msg=t('使用本机推理','Local inference')}
  if(d.status==='running'){title=t('准备模型','Getting weights');msg=gib(d.received)+' / '+gib(d.total);progress=d.total?100*d.received/d.total:null}
  if(j){
    title=labels[j.stage]||j.stage
    const fallback=j.retry_stream&&j.stage!=='retry_stream'?t('逐层重试 · ','Offload retry · '):''
    msg=fallback+j.name+' · '+j.progress+'%'+(j.steps?' · '+j.step+'/'+j.steps:'')
    progress=j.progress
  }
  $('statusTitle').textContent=title;$('statusText').textContent=msg
  $('progress').hidden=progress===null;$('progress').value=progress||0
}
function diagnostics(){
  const s=sys.system
  $('diagnostics').innerHTML='<div class="line"><h2>'+t('设备与环境','System')+'</h2><span class="tag">v'+esc(s.version)+'</span></div>'+
    (s.gpus?.map((g,i)=>'<div class="diagnostic">GPU '+i+' · '+esc(g.name)+'<br><span class="fine">'+t('可用显存 ','Free ')+mbFree(g)+' · SM '+esc(g.cap)+'<br>'+t('驱动版本 ','Driver ')+esc(g.driver)+'</span></div>').join('')||'<p class="warn">'+t('尚未检测到 NVIDIA GPU，请检查驱动。','NVIDIA GPU unavailable. Check your driver.')+'</p>')+
    '<p>Python '+esc(s.python)+'</p><p class="fine">'+(s.missing?.length?t('缺少依赖 ','Missing ')+esc(s.missing.join(', ')):t('核心依赖可用','Core packages found'))+'</p><p class="fine">DashScope · '+(s.director?t('已设置环境密钥','Key in environment'):t('未配置，仅影响联网导演','Not configured. Optional for cloud direction.'))+'</p>'
}
function paths(){
  if(pathsDirty)return
  const key=json(sys.paths)
  if($('paths').dataset.key===key)return
  $('paths').dataset.key=key
  const names={models:t('模型','Models'),outputs:t('输出','Outputs'),temp:t('临时文件','Temporary files'),userdata:t('用户数据','User data'),logs:t('运行日志','Logs')}
  $('paths').innerHTML=Object.entries(sys.paths).map(([k,v])=>'<div class="directory"><span>'+names[k]+'</span><div class="line"><input aria-label="'+names[k]+'" type="text" id="path-'+k+'" value="'+esc(v)+'">'+(window.vidu?'<button class="square" data-pick="'+k+'" title="'+t('选择','Browse')+'">'+icon('folder-search')+'</button>':'')+'<button class="square" data-path="'+k+'" title="'+t('打开','Open')+'">'+icon('folder-open')+'</button></div></div>').join('')
}
function renderModels(){
  $('modelDir').textContent=sys.paths.models;$('capacity').textContent=t('磁盘可用 ','Available ')+gib(sys.free)
  const cards=$('cards'),key=json(sys.models)
  if(cards.dataset.key===key)return
  cards.dataset.key=key
  const focused=document.activeElement
  const modelId=focused?.closest('#cards [data-model]')?.dataset.model
  const control=focused?.matches('summary')?'summary':['download','verify','choose'].find(k=>focused?.dataset[k])
  const expanded=new Set(all('#cards details[open]').map(d=>d.closest('[data-model]').dataset.model))
  cards.innerHTML=sys.models.map(m=>{
    const [kind,variant]=m.model.split('-')
    return '<article data-model="'+m.model+'"><div class="line"><h2>'+(kind==='avatar'?t('数字人','Avatar'):t('视频编辑','Editing'))+' <b>'+(variant==='mini'?'Mini':'Pro')+'</b></h2><span class="tag '+(m.ready?'ready':'')+'">'+(m.ready?t('文件齐全','Available'):t('缺少 ','Missing ')+m.missing.length+t(' 项',' files'))+'</span></div>'+
    '<p>'+gib(m.total)+' · '+(m.count-m.missing.length)+' / '+m.count+t(' 个文件',' files')+'</p>'+
    (m.ready?'':'<progress value="'+(m.total-m.needed)+'" max="'+m.total+'"></progress><p>'+t('本地已有 ','On disk ')+gib(m.total-m.needed)+(m.partial?' · '+t('含未完成分片 ','Partial ')+gib(m.partial):'')+'</p>')+
    (m.ready?'':'<details'+(expanded.has(m.model)?' open':'')+'><summary class="fine">'+t('还需 ','Need ')+gib(m.needed)+'　·　'+t('查看缺失项','Missing files')+'</summary><div class="files">'+m.missing.map(esc).join('<br>')+'</div></details>')+
    '<div class="line actions">'+(m.ready?'<button class="primary" data-choose="'+m.model+'">'+t('使用此模型','Use model')+'</button>':'<button class="primary" data-download="'+m.model+'">'+icon('download')+t('下载 / 续传','Download / Resume')+'</button>')+'<button data-verify="'+m.model+'">'+t('校验并修复','Verify & repair')+'</button></div></article>'
  }).join('')
  if(modelId&&control){
    const card=all('#cards [data-model]').find(el=>el.dataset.model===modelId)
    const next=card?.querySelector(control==='summary'?'summary':'[data-'+control+']')||card?.querySelector('.primary')
    next?.focus({preventScroll:true})
  }
}
function transfer(){
  const d=state.download
  $('transfer').hidden=!d.status||d.status==='idle'
  if($('transfer').hidden)return
  $('transferStatus').textContent=d.status==='running'?(labels[d.recent?.stage]||t('准备模型','Downloading')):labels[d.status]
  $('transferCounts').textContent=d.count+' / '+d.filecount+' · '+gib(d.received)+' / '+gib(d.total)
  $('pauseDownload').hidden=d.status!=='running'
  $('transferProgress').max=d.total||1;$('transferProgress').value=d.received||0
  $('transferDetail').textContent=d.error||d.latest||''
}
async function scan(){
  const precision=page==='models'?$('downloadPrecision').value:downloadFormat()
  const id=++scanId
  const details=await api('system?precision='+precision)
  if(id!==scanId)return
  sys=details;sysPrecision=precision
  const gpus=sys.system.gpus||[],g=gpus[Number($('gpu').value)]
  $('device').querySelector('span').textContent=g?g.name.replace(/NVIDIA |GeForce | Laptop GPU/g,''):t('检查设备','Devices')
  $('device').querySelector('i').classList.toggle('online',!!g);$('device').title=g?mbFree(g):'GPU'
  for(const [i,gpu] of gpus.entries())if(!$('gpu').options[i])$('gpu').add(new Option('GPU '+i,i))
  $('multi').disabled=gpus.length<4||Boolean(window.vidu?.windows)
  if($('multi').disabled)$('multi').checked=false
  diagnostics();paths()
  if(page==='models')renderModels()
  transfer();dock()
}
async function download(which,verify=false){
  const intent=++downloadIntent
  const names=which==='all'?models:[which]
  const precision=$('downloadPrecision').value
  const request={models:names,precision,verify}
  const plan=await post('plan',request)
  if(intent!==downloadIntent||page!=='models'||precision!==$('downloadPrecision').value)return
  if(plan.needed>plan.free)return toast(t('空间不足，还差 ','Not enough space. Short by ')+gib(plan.needed-plan.free))
  const message=t('从 Hugging Face 读取固定版本。预计下载 ','Pinned files from Hugging Face. Estimated download ')+gib(plan.needed)+t('，完成后剩余 ',' · remaining ')+gib(plan.free-plan.needed)+t('。校验发现损坏的文件会重新下载。请确认适用地区及各权重许可。',' after completion. Damaged files will be replaced. Check territorial and model licenses.')
  confirmAction(verify?t('校验并修复','Verify & repair'):t('确认下载','Download models'),message,t('开始','Start'),async()=>{
    await post('download',request);poll()
  })
}
async function check(request){
  if(!$('seed').value)throw Error(t('请填写随机种子','Enter a seed'))
  if(avatar()&&!$('duration').value)throw Error(t('请填写时长','Set a duration'))
  const r=await post('preflight',request)
  if(!currentRequest(request))return
  $('info').textContent='✓ '+r.width+' × '+r.height+'  ·  '+(r.estimated&&r.frames!=null?'≈ ':'')+framesText(r.frames)+'  ·  '+r.segments+t(' 段提示',' prompts')+(r.warning?' · '+r.warning:'')
  return r
}
const currentRequest=request=>mode==='offline'&&!pendingUploads.size&&json(payload())===json(request)
async function action(run){
  if(page!=='create'){navigate('create');await scan();return}
  if(mode==='live'){setMode('offline');return}
  if(apiBusy||openingLive||leavingLive)return
  if(pendingUploads.size)return toast(t('请等素材上传完成','Wait for the media upload to finish'))
  apiBusy=true;$('generate').disabled=$('check').disabled=true
  const request=structuredClone(payload())
  try{
    if(!await check(request))return
    if(!run)return toast(t('预检通过，未提交生成任务。','Inputs checked. No job submitted. ')+$('info').textContent)
    const details=await api('system?precision='+request.precision)
    if(!currentRequest(request))return
    if(!details.models.find(m=>m.model===request.model)?.ready){
      $('downloadPrecision').value=request.precision
      return confirmAction(t('素材已通过预检','Inputs checked'),t('当前权重未齐全。请在模型管理中选择已有目录或继续下载。','Select an existing folder or resume the model download.'),t('管理模型','Models'),()=>navigate('models'))
    }
    if(!details.system.gpus?.length||details.system.missing?.length)return navigate('settings')
    const result=await post('jobs',request)
    lastJob={id:result.id,request};selected=result.id
    if(currentRequest(request)&&(currentResult||previewed)){currentResult=null;viewer()}
    toast(t('已加入任务队列','Added to queue'));await poll()
  }catch(e){
    if(!currentRequest(request))return
    $('info').textContent=e.message;toast(e.message,8000)
    if(page!=='create')return
    const field=/音频/.test(e.message)?$('audioHint')||$('media'):/视频|图|首帧/.test(e.message)?$('media'):$('prompt')
    field.scrollIntoView({block:'nearest'});if(field===$('prompt'))field.focus()
  }finally{apiBusy=false;$('check').disabled=false;dock()}
}
function selectJob(id){
  if(id!==selected){historyIntent++;selected=id}
}
async function openJob(id,review=false){
  selectJob(id)
  renderJobs()
  const intent=++historyIntent
  const data=await api('jobs/'+id)
  if(page!=='jobs'||intent!==historyIntent||selected!==id)return
  usePayload(data.payload)
  if(review){lastJob=null;currentResult=id;viewer()}
}
function renderJobs(force=false){
  const kind=$('filter').value
  const jobs=state.jobs.filter(j=>!kind||(kind==='favorite'?j.favorite:kind==='active'?active(j):kind==='failed'?['failed','interrupted'].includes(j.status):j.status===kind))
  if(!jobs.some(j=>j.id===selected))selectJob(jobs[0]?.id)
  const key=json([kind,jobs,selected,state.paused])
  if(!force&&lastRendered===key)return
  lastRendered=key
  const focused=document.activeElement
  const focusedJob=focused?.closest('#queue [data-job]')?.dataset.job
  const focusedAction=focused?.dataset.act
  $('pauseQueue').textContent=state.paused?t('继续队列','Resume'):t('暂停队列','Pause')
  $('queue').innerHTML=jobs.map(j=>'<article tabindex="0" class="job '+(j.id===selected?'selected':'')+'" data-job="'+j.id+'"><div class="line"><strong>'+esc(j.name)+'</strong><span class="tag">'+esc(labels[j.stage]||j.stage)+'</span></div><div class="line fine"><span>'+j.model+'</span><span>'+stamp(j)+'</span></div>'+(active(j)?'<progress value="'+j.progress+'" max="100"></progress>':'')+
    '<div class="right"><button data-act="favorite">'+icon('star')+(j.favorite?t('已收藏','Saved'):t('收藏','Favorite'))+'</button><button data-act="restore">'+t('复用参数','Reuse')+'</button>'+(active(j)?'<button data-act="cancel">'+t('取消','Cancel')+'</button>':'<button data-act="retry">'+t('再次生成','Retry')+'</button>')+'</div></article>').join('')||'<article>'+empty(t('没有匹配的任务','No matching jobs'),t('生成后可在这里查看进度与成片','Find your jobs and results here'))+'</article>'
  if(focusedJob){
    const card=all('#queue [data-job]').find(el=>el.dataset.job===focusedJob)
    const button=focusedAction&&card?.querySelector('[data-act="'+focusedAction+'"]')
    const focusTarget=button||card
    focusTarget?.focus({preventScroll:true})
  }
  const j=jobs.find(j=>j.id===selected)
  const identity=j?.id+'-'+j?.status+'-'+j?.available+'-'+j?.frame
  if($('detail').dataset.key===identity)return
  $('detail').dataset.key=identity
  $('detail').innerHTML=!j?empty(t('任务详情','Job details'),t('选择左侧任务查看','Choose a job')):'<div class="heading"><h2>'+esc(j.name)+'</h2><span class="tag">'+j.model+'</span></div><div class="stage">'+(j.available?'<video controls src="/api/result/'+j.id+'/video"></video>':j.frame?'<img alt="" src="/api/result/'+j.id+'/preview?v='+j.frame+'">':empty(labels[j.status],j.status==='done'?t('文件已移动','File moved'):j.model))+'</div><p class="fine">'+j.description.width+' × '+j.description.height+' · '+framesText(j.description.frames)+(j.seconds?' · '+Math.round(j.seconds)+' s':'')+'</p><p class="warn">'+esc(j.error)+'</p>'+(j.available?'<div class="line actions"><button id="review">'+t('载入并对比','Review')+'</button><button id="report">'+t('生成报告','View report')+'</button><button id="reveal">'+t('定位成片','Reveal file')+'</button></div>':'')
  if(j?.available){
    $('review').onclick=()=>openJob(j.id,true)
    $('report').onclick=async()=>{
      const intent=++historyIntent
      const report=await api('result/'+j.id+'/report')
      if(page==='jobs'&&selected===j.id&&intent===historyIntent)dialog(t('生成报告','Report'),'<pre>'+esc(JSON.stringify(report,null,2))+'</pre>')
    }
    $('reveal').onclick=async()=>{const data=await api('jobs/'+j.id);if(window.vidu)await window.vidu.reveal(data.output);else toast(data.output)}
  }
}
let pollTask
function poll(refresh=false){
  if(pollTask)return refresh?pollTask.then(()=>poll()):pollTask
  pollTask=pollOnce().finally(()=>{pollTask=null})
  return pollTask
}
async function pollOnce(){
  try{
    const prev=state;state=await api('state')
    if(state.notices?.length&&!poll.showedNotice){
      poll.showedNotice=true
      const lines=state.notices.map(n=>n.file+' → '+n.backup)
      toast(t('已保留损坏文件并恢复启动：','Startup recovered. Invalid files were saved as: ')+lines.join('，'),12000)
    }
    if(prev.download.status==='running'&&state.download.status!=='running'||!sys?.system?.updated&&state.system.updated)await scan()
    if(page==='jobs')renderJobs()
    if(page==='models'){
      transfer()
      if(!document.querySelector('#cards details[open]')&&Date.now()-(poll.modelTime||0)>8000){
        poll.modelTime=Date.now()
        await scan()
      }
    }
    const job=state.jobs.find(j=>j.id===lastJob?.id)
    if(job&&page==='create'&&currentRequest(lastJob.request)){
      if(job.available){lastJob=null;currentResult=job.id;viewer();toast(t('成片已保存','Video saved'))}
      else if(active(job))previewJob(job)
      else{lastJob=null;viewer();toast(job.error||(job.status==='done'?t('未找到成片，请检查输出目录','Video missing. Check the output folder.'):labels[job.status]||job.status),8000)}
    }else if(previewed&&page==='create'&&mode==='offline')viewer()
    dock()
  }catch(e){$('statusTitle').textContent=t('正在重新连接','Reconnecting');$('statusText').textContent=e.message}
}
async function exitLive(){
  if(leavingLive||mode!=='live')return
  const frame=$('live').querySelector('iframe')
  leavingLive=true;dock()
  all('[data-mode]').forEach(b=>b.disabled=true)
  try{
    const response=await fetch('/live/stop',{
      method:'POST',headers:{'X-Vidu-Action':'confirm'},signal:AbortSignal.timeout(8000),
    })
    if(!response.ok){
      const issue=await response.json().catch(()=>({}))
      throw Error(issue.detail||'HTTP '+response.status)
    }
    frame?.contentWindow?.dispatchEvent(new Event('vidus3:dispose'))
    needsLiveIdle=true
    displayMode('offline')
  }catch(e){toast(t('暂时无法退出实时，请重试。','Could not exit Live. Try again.')+' '+e.message,8000)}
  finally{leavingLive=false;all('[data-mode]').forEach(b=>b.disabled=false);dock()}
}
async function reopenLive(){
  openingLive=true;dock()
  const button=document.querySelector('[data-mode=live]')
  button.disabled=true
  try{
    const deadline=Date.now()+8000
    while(page==='create'&&Date.now()<deadline){
      const response=await fetch('/live/status',{signal:AbortSignal.timeout(2500)})
      if(!response.ok)throw Error('HTTP '+response.status)
      if(!(await response.json()).busy){
        needsLiveIdle=false
        if(page==='create'&&mode==='offline')displayMode('live')
        return
      }
      await new Promise(resolve=>setTimeout(resolve,250))
    }
    if(page==='create')toast(t('上一次会话仍在释放资源，请稍后重试','The previous session is still closing. Try again shortly.'))
  }catch(e){toast(e.message,8000)}
  finally{openingLive=false;button.disabled=false;dock()}
}
function setMode(next){
  if(leavingLive||openingLive)return
  if(mode==='live'&&next==='offline')return exitLive()
  if(next==='live'&&state.download.status==='running'){
    return toast(t('请先暂停或完成权重下载，再打开实时互动','Pause or finish the model download before opening Live'))
  }
  if(next==='live'&&needsLiveIdle)return reopenLive()
  displayMode(next)
}
function displayMode(next){
  mode=next;const live=mode==='live'
  all('[data-mode]').forEach(b=>{
    const chosen=b.dataset.mode===next
    b.classList.toggle('on',chosen);b.setAttribute('aria-pressed',String(chosen))
  })
  $('offline').hidden=live;$('live').hidden=!live;$('variant').disabled=live
  $('live').replaceChildren()
  if(live){
    const frame=document.createElement('iframe')
    const query=new URLSearchParams({model:model(),lang:t('zh','en')})
    for(const key of ['resolution','precision','placement','attention','text_device','seed','gpu']){
      if($(key).value!=='')query.set(key,$(key).value)
    }
    frame.title='Vidu S3 Studio'
    frame.allow='camera; microphone; autoplay; fullscreen'
    frame.src='/live/?'+query
    $('live').append(frame)
  }
  dock()
}
window.addEventListener('message',event=>{
  if(event.origin===location.origin&&event.data?.type==='vidus3:close'
    &&event.source===$('live').querySelector('iframe')?.contentWindow)exitLive()
})
function removeTimeline(id){
  const event=id[0]==='e',i=Number(id.slice(1)),list=event?events:segments
  before()
  if(event){
    for(const key of eventSlotKeys.get(list[i])||[])pendingUploads.delete(key)
  }else if(list[i+1])list[i+1].start=list[i].start
  else if(list[i-1])list[i-1].end=list[i].end
  list.splice(i,1)
  if(segments&&!segments.length){segments=null;$('prompt').value=''}
  sync();timeline()
}
document.addEventListener('click',async e=>{
  const b=e.target.closest('button'),j=e.target.closest('[data-job]')
  if(j&&!b){selectJob(j.dataset.job);renderJobs();return}
  if(!b)return
  const d=b.dataset
  if(d.page||d.open){if(d.page==='models')$('downloadPrecision').value=downloadFormat();navigate(d.page||d.open);if(d.page==='create')scan()}
  if(d.task)switchTask(d.task)
  if(d.mode&&mode!==d.mode)setMode(d.mode)
  if(d.theme)skin(d.theme)
  if(d.social&&window.vidu?.social)await window.vidu.social(d.social)
  if(d.clear)assign(d.clear,null)
  if(d.remove)removeTimeline(d.remove)
  if(d.pick){const result=await window.vidu.pick($('path-'+d.pick).value);if(result){$('path-'+d.pick).value=result;pathsDirty=true}}
  if(d.path){const path=sys?.paths[d.path];if(!path)return;if(window.vidu)await window.vidu.openFolder(path);else toast(path)}
  if(d.license!==undefined){const text=await api('license');dialog(t('许可与声明','Licenses'),'<pre>'+esc(text.content)+'</pre>')}
  if(d.download||d.verify)download(d.download||d.verify,!!d.verify)
  if(d.choose){const [which,v]=d.choose.split('-');switchTask(which);$('variant').value=v;if(downloadFormat()!==$('downloadPrecision').value)$('precision').value=$('downloadPrecision').value;precisionOptions();save();navigate('create');scan()}
  if(d.act&&j){
    const id=j.dataset.job
    if(d.act==='restore')return openJob(id)
    const key=id+'/'+d.act
    if(jobActions.has(key))return
    jobActions.add(key);b.disabled=true
    const intent=historyIntent
    try{
      const r=await post('jobs/'+key)
      if(d.act==='retry'){
        if(page==='jobs'&&intent===historyIntent){
          $('filter').value=''
          await poll(true)
          if(page==='jobs'&&intent===historyIntent){selectJob(r.id);renderJobs()}
        }else await poll(true)
        toast(t('已加入任务队列','Added to queue'))
      }else await poll(true)
    }finally{jobActions.delete(key);b.disabled=false}
  }
})
document.addEventListener('change',e=>{
  const el=e.target,d=el.dataset
  if(d.file){upload(d.file,el.files[0]);el.value=''}
  if(d.time)changeTime(d.time,el.valueAsNumber)
  if(d.end!==undefined){
    const i=Number(d.end),end=snap(el.valueAsNumber),next=segments[i+1]
    if(!Number.isFinite(end)||end<=segments[i].start||(next&&end>=next.end)){
      toast(t('请输入有效的分段结束时间','Enter a valid segment end time'))
    }else{
      before();segments[i].end=end
      if(next)next.start=end
      sync()
    }
    timeline()
  }
  if(opts.includes(el.id)){
    if(['placement','precision','multi','variant'].includes(el.id))precisionOptions()
    save();dock()
    if(el.id==='duration')timeline()
    if(['precision','gpu','variant','multi'].includes(el.id))scan()
    if(el.id==='keep_audio')viewer()
  }
})
document.addEventListener('input',e=>{
  if(e.target.closest('#offline'))$('info').textContent=''
  if(e.target.closest('#paths'))pathsDirty=true
  if(e.target.dataset.segment!==undefined){segments[e.target.dataset.segment].prompt=e.target.value;sync()}
  if(opts.includes(e.target.id)){count();save()}
})
document.addEventListener('focusin',e=>{if(e.target.matches('#prompt,[data-segment]'))before()})
document.addEventListener('keydown',e=>{
  if(e.isComposing||e.keyCode===229||e.repeat||e.defaultPrevented)return
  if(e.target.matches('[data-job]')&&e.key==='Enter'){selectJob(e.target.dataset.job);renderJobs()}
  if(e.ctrlKey&&e.key==='Enter'&&page==='create'&&mode==='offline'&&!$('modal').open){e.preventDefault();action(true)}
})
for(const type of ['dragover','dragleave','drop'])document.addEventListener(type,e=>{
  e.preventDefault()
  const slot=e.target.closest('[data-drop]')
  if(slot){
    slot.classList.toggle('drag',type==='dragover')
    if(type==='drop')upload(slot.dataset.drop,e.dataTransfer.files[0])
    return
  }
  const stage=e.target.closest('#stage')
  if(!stage||page!=='create'||mode!=='offline')return
  stage.classList.toggle('drag',type==='dragover')
  if(type!=='drop')return
  const files=[...e.dataTransfer.files]
  const find=(mime,extensions)=>files.find(f=>f.type.startsWith(mime+'/')||extensions.test(f.name))
  const targets=avatar()?{
    image:find('image',/\.(png|jpe?g|webp)$/i),
    audio:find('audio',/\.(wav|mp3|flac|ogg|m4a|aac|opus)$/i),
  }:{video:find('video',/\.(mp4|mov|avi|webm|mkv|m4v)$/i)}
  if(!Object.values(targets).some(Boolean))toast(t('请拖入当前任务支持的素材','Drop media supported by the current task'))
  for(const [key,file] of Object.entries(targets))if(file)upload(key,file)
})
$('templates').onclick=templates;$('sample').onclick=sample
$('undo').onclick=()=>{if(undoList.length)restore(JSON.parse(undoList.pop()));else toast(t('暂无可撤销的修改','Nothing to undo'))}
$('addEvent').onclick=addEvent;$('toTimeline').onclick=addSegment;$('timelinePanel').ontoggle=()=>{if($('timelinePanel').open)waveform()}
$('dice').onclick=()=>{$('seed').value=crypto.getRandomValues(new Uint32Array(1))[0];save()}
$('stop').onclick=async()=>{
  const id=state.current
  if(!id||$('stop').disabled)return
  stoppingJob=id;dock()
  try{await post('jobs/'+id+'/cancel');await poll(true)}
  finally{stoppingJob=null;dock()}
}
$('generate').onclick=()=>action(true);$('check').onclick=()=>action(false)
$('fullscreen').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('stage').requestFullscreen()
$('filter').onchange=()=>renderJobs(true)
$('pauseQueue').onclick=async()=>{
  const button=$('pauseQueue')
  if(button.disabled)return
  button.disabled=true
  try{await post('queue/'+(state.paused?'resume':'pause'));await poll(true)}
  finally{button.disabled=false}
}
$('pauseDownload').onclick=async()=>{
  const button=$('pauseDownload')
  if(button.disabled)return
  button.disabled=true
  try{await post('download/pause');await poll(true)}
  finally{button.disabled=false}
}
$('downloadPrecision').onchange=scan;$('scan').onclick=async()=>{await scan();toast(t('扫描完成','Scan complete'))}
$('all').onclick=()=>download('all')
$('savePaths').onclick=async()=>{
  if(!sys||$('savePaths').disabled)return
  const button=$('savePaths'),fields=$('paths')
  button.disabled=true;fields.inert=true
  try{
    await post('settings',Object.fromEntries(Object.keys(sys.paths).map(k=>[k,$('path-'+k).value])))
    pathsDirty=false
    $('paths').dataset.key=''
    await scan();await poll();toast(t('设置已保存','Saved'))
  }finally{button.disabled=false;fields.inert=false}
}
$('release').onclick=async()=>{await post('release');toast(t('已释放空闲显存','Unused memory released'))}
$('refresh').onclick=async()=>{await post('refresh');await scan();toast(t('检测完成','Check complete'))}
let notifiedUpdate
function renderUpdate(update,notify=false){
  const {phase,version,next,automatic,enabled,received,total,error}=update
  $('appVersion').textContent='v'+version
  $('updateAutomatic').checked=automatic
  $('updateAutomatic').disabled=!enabled
  const busy=['checking','downloading','verifying'].includes(phase)
  $('updateCheck').disabled=!enabled||busy
  $('updateDownload').hidden=!['available','error'].includes(phase)||!next
  $('updateInstall').hidden=phase!=='ready'
  $('updateProgress').hidden=phase!=='downloading'
  $('updateProgress').value=received||0
  $('updateProgress').max=total||1
  const message={
    idle:t('应用更新来自 GitHub。新版本准备好后，由你选择何时重启。','Updates come from GitHub. Choose when to restart after an update is ready.'),
    unavailable:t('完整便携版支持应用更新。','App updates are available in the portable build.'),
    checking:t('正在检查更新…','Checking for updates…'),
    current:t('已是最新版本。','You are using the latest release.'),
    available:t('发现新版 ','New release ') + next,
    manual:t('请在发布页面下载新版安装包。','Download the new installer from the release page.'),
    downloading:t('下载更新 ','Downloading update ') + gib(received||0)+' / '+gib(total||0),
    verifying:t('正在校验和准备更新…','Verifying and preparing the update…'),
    ready:t('新版已准备好，重启后生效。','Update ready. Restart to apply it.'),
    error:t('更新暂未完成。','The update could not finish.')+' '+(error||''),
  }[phase]
  if($('updateStatus').textContent!==message)$('updateStatus').textContent=message
  if(notify&&phase==='ready'&&notifiedUpdate!==next){
    notifiedUpdate=next;toast(t('应用更新已准备好，可在设置中重启。','An update is ready. Restart from Settings.'),7000)
  }
}
if(window.vidu?.updates){
  const command=(action,value)=>window.vidu.updates(action,value)
  const refreshUpdate=async()=>{try{renderUpdate(await command('status'),true)}catch{}}
  $('updateCheck').onclick=async()=>renderUpdate(await command('check'))
  $('updateDownload').onclick=async()=>renderUpdate(await command('download'))
  $('updateAutomatic').onchange=async e=>renderUpdate(await command('automatic',e.target.checked))
  $('updateReleases').onclick=()=>command('releases')
  $('updateInstall').onclick=async()=>{
    document.body.inert=true
    try{
      const result=await command('install')
      if(result.error==='busy')toast(t('请先结束生成、下载或实时会话，确认草稿已保存后再更新。','Finish jobs, downloads and live sessions, and save the draft before updating.'),8000)
      if(result.restarting)toast(t('正在重启…','Restarting…'))
    }finally{document.body.inert=false}
  }
  refreshUpdate()
  setInterval(refreshUpdate,1500)
}else $('updatesPanel').hidden=true
localize();skin(localStorage.skin||'pink');restore(get('draft.'+task,{}));setMode('offline');navigate('create');scan().then(()=>poll());setInterval(poll,1400)
