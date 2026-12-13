'use strict'
const {app, BrowserWindow, dialog, session, ipcMain, shell, Menu}=require('electron')
const {spawn}=require('node:child_process')
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto')
const {createInterface}=require('node:readline')
const {pathToFileURL}=require('node:url')
const {Updates,confirmBoot,rollback,RELEASES}=require('./updates')
const social=require('./social')
const pkg=require('./package.json')
const home=path.resolve(process.env.VIDU_HOME || (app.isPackaged?path.dirname(process.execPath):path.dirname(__dirname)))
const runtime=path.join(home,app.isPackaged?'runtime':'.build/runtime','python.exe')
const profile=path.join(home,'userdata','desktop')
const updates=new Updates({enabled:app.isPackaged,resources:app.isPackaged?process.resourcesPath:__dirname,
  profile,runtime,script:path.join(__dirname,'update_stage.py'),pkg})
fs.mkdirSync(profile,{recursive:true})
app.setPath('userData',profile)
app.setAppUserModelId('org.t8.vidus3')
if(!app.requestSingleInstanceLock()){app.quit()}else{
  app.on('second-instance',()=>{if(win){if(win.isMinimized())win.restore();win.show();win.focus()}})
  app.whenReady().then(start).catch(fail)
}
let win,worker,origin='',quitting=false,waitingForWorker=false,opening=false,checking=false
const key=crypto.randomBytes(32).toString('hex')
function fail(e){
  if(quitting)return
  quitting=true
  if(app.isPackaged){
    try{
      if(rollback(process.resourcesPath,pkg.version)){
        dialog.showErrorBox('Vidu S3 · 更新恢复 / Update recovery','新版未能启动，即将重新打开上一个版本。\nThe new release could not open. The previous release will restart.')
        app.relaunch()
        app.quit()
        return
      }
    }catch{}
  }
  dialog.showErrorBox('Vidu S3 · 启动失败',String(e?.message||e).replaceAll(key,'[redacted]')+'\n'+home)
  app.quit()
}
function same(url){try{return new URL(url).origin===origin}catch{return false}}
function verify(event){
  if(!win||event.sender!==win.webContents||event.senderFrame!==win.webContents.mainFrame||!same(event.senderFrame.url))throw Error('Invalid sender')
}
function validate(p,dir){
  if(typeof p!=='string'||!path.isAbsolute(p)||p.startsWith('\\\\')||p.startsWith('//'))throw Error('需要本机绝对路径')
  p=fs.realpathSync(p)
  if(dir?!fs.statSync(p).isDirectory():!fs.statSync(p).isFile()||path.extname(p).toLowerCase()!=='.mp4')throw Error('无效的文件或目录')
  return p
}
function expose(){
  const prefs=path.join(profile,'drafts.json')
  ipcMain.on('draft:load',e=>{
    let data={}
    if(same(e.senderFrame?.url)&&e.senderFrame===win?.webContents.mainFrame){
      try{data=JSON.parse(fs.readFileSync(prefs,'utf8'))}catch{}
    }
    e.returnValue=data
  })
  ipcMain.on('draft:save',(e,data)=>{
    if(!same(e.senderFrame?.url)||e.senderFrame!==win?.webContents.mainFrame){e.returnValue=false;return}
    let saved=false
    try{
      const txt=JSON.stringify(data)
      if(Buffer.byteLength(txt,'utf8')<=8*1024*1024){
        fs.writeFileSync(prefs+'.tmp',txt)
        fs.renameSync(prefs+'.tmp',prefs)
        saved=true
      }
    }catch{}
    e.returnValue=saved
  })
  ipcMain.handle('folder:pick',async(e,p)=>{
    verify(e)
    const r=await dialog.showOpenDialog(win,{title:'Vidu S3 · 选择本地目录',defaultPath:typeof p==='string'&&/^[A-Za-z]:[\\/]/.test(p)?p:home,properties:['openDirectory','createDirectory']})
    if(!r.canceled)return validate(r.filePaths[0],true)
  })
  ipcMain.handle('folder:open',async(e,p)=>{
    verify(e)
    const err=await shell.openPath(validate(p,true));if(err)throw Error(err)
  })
  ipcMain.handle('result:show',(e,p)=>{verify(e);shell.showItemInFolder(validate(p,false))})
  ipcMain.handle('social:open',(e,id)=>{
    verify(e)
    if(typeof id!=='string'||!Object.hasOwn(social,id))throw Error('Unknown link')
    return shell.openExternal(social[id])
  })
  ipcMain.handle('update:command',async(e,command,value)=>{
    verify(e)
    if(command==='status')return updates.status()
    if(command==='automatic'){
      const status=updates.setAutomatic(value)
      if(value===true)updates.check(true)
      return status
    }
    if(command==='check')return updates.check(false)
    if(command==='download')return updates.download()
    if(command==='releases')return shell.openExternal(RELEASES)
    if(command!=='install')throw Error('Unknown update action')
    if(quitting||checking)return {error:'busy'}
    checking=true
    try{
      const ready=await win.webContents.executeJavaScript(
        "fetch('/api/activity',{signal:AbortSignal.timeout(2500)})"+
        ".then(r=>{if(!r.ok)throw Error('status');return r.json()})"+
        ".then(s=>!s.active&&!document.querySelector('#live iframe')&&window.vidu.flushDraft())"
      ).catch(()=>false)
      if(!ready)return {error:'busy'}
      updates.install()
      app.relaunch()
      setImmediate(()=>app.quit())
      return {restarting:true}
    }finally{checking=false}
  })
}
async function start(){
  Menu.setApplicationMenu(null)
  expose()
  session.defaultSession.setPermissionCheckHandler((contents,perm,src)=>Boolean(contents&&contents===win?.webContents&&same(src)&&perm==='media'))
  session.defaultSession.setPermissionRequestHandler(async(contents,perm,cb,details)=>{
    if(contents!==win?.webContents||perm!=='media'||!same(details.requestingUrl))return cb(false)
    const devices=(details.mediaTypes||[]).map(x=>x==='audio'?'麦克风':'摄像头').join('、')
    let allowed=false
    try{
      const result=await dialog.showMessageBox(win,{type:'question',message:'允许本次会话使用'+(devices||'音视频设备')+'？',buttons:['取消','允许'],defaultId:0,cancelId:0})
      allowed=result.response===1
    }catch{}
    cb(allowed)
  })
  win=new BrowserWindow({width:1430,height:955,minHeight:600,minWidth:760,show:!process.env.VIDU_TEST_HIDDEN,
    backgroundColor:'#fff7fa',title:'Vidu S3 · By T8star',webPreferences:{backgroundThrottling:false,contextIsolation:true,nodeIntegration:false,sandbox:true,preload:path.join(__dirname,'preload.js')}})
  win.webContents.setWindowOpenHandler(()=>({action:'deny'}))
  win.webContents.on('will-navigate',e=>{if(!same(e.url))e.preventDefault()})
  win.webContents.on('will-frame-navigate',e=>{if(!same(e.url))e.preventDefault()})
  win.on('close',async e=>{
    if(quitting||!origin)return
    e.preventDefault()
    if(checking)return
    checking=true
    try{
      const active=await win.webContents.executeJavaScript(`
        fetch('/api/activity',{signal:AbortSignal.timeout(1500)})
          .then(r=>{if(!r.ok)throw Error('status');return r.json()})
          .then(s=>Boolean(s.active || document.querySelector('#live iframe')))
      `).catch(()=>null)
      if(active!==false){
        const message=active?'仍有活动任务，确定停止并退出？':'暂时无法确认任务状态，确定退出？'
        const res=await dialog.showMessageBox(win,{type:'question',message,detail:'下载分片会保留，排队任务将在重开后保持暂停。',buttons:['继续运行','停止并退出'],cancelId:0,defaultId:0})
        if(res.response===0)return
      }
    }catch{}finally{checking=false}
    quitting=true;app.quit()
  })
  const splash=path.join(__dirname,'ui','start.html')
  await win.loadFile(splash)
  const log=path.join(profile,'startup.log')
  if(fs.existsSync(log)&&fs.statSync(log).size>2**20)fs.renameSync(log,log+'.1')
  const out=fs.createWriteStream(log,{flags:'a'})
  out.on('error',()=>{})
  for(const dir of ['models','temp','outputs','logs'])fs.mkdirSync(path.join(home,dir),{recursive:true})
  const env={...process.env,VIDU_SESSION_TOKEN:key,VIDU_DESKTOP:'1',VIDU_HOME:home,
    PYTHONNOUSERSITE:'1',PYTHONUTF8:'1',HF_HUB_DISABLE_TELEMETRY:'1',TOKENIZERS_PARALLELISM:'false',
    TRITON_CACHE_DIR:path.join(home,'temp','triton'),TORCHINDUCTOR_CACHE_DIR:path.join(home,'temp','inductor'),
    TEMP:path.join(home,'temp'),TMP:path.join(home,'temp')}
  delete env.PYTHONPATH;delete env.PYTHONHOME;delete env.VIRTUAL_ENV
  worker=spawn(runtime,['-I','-X','utf8','-u',path.join(__dirname,'backend.py')],{cwd:home,env,windowsHide:true,stdio:'pipe'})
  worker.on('error',fail)
  let startupError=''
  worker.on('close',code=>{if(!quitting)fail(Error((startupError||'本地引擎已退出 ('+code+')')+'\n'+log))})
  worker.stdin.on('error',()=>{})
  const logLine=line=>out.write(new Date().toISOString()+' '+line.replaceAll(key,'[redacted]').replace(/(?:hf_|sk-)[\w.-]+|https?:\/\/\S+/g,'[redacted]')+'\n')
  createInterface({input:worker.stderr}).on('line',logLine)
  let ready=false,restoring=false
  const deadline=setTimeout(()=>{
    logLine(opening?'Timed out opening workspace':'Timed out starting backend')
    fail(Error('启动超时，请查看 '+log))
  },60000)
  deadline.unref()
  // A mouse Back command used to leave the original file page spinning forever.
  win.webContents.on('did-finish-load',()=>{
    if(quitting||!ready||restoring||win.webContents.getURL()!==pathToFileURL(splash).href)return
    restoring=true
    logLine('Restoring workspace after return to splash')
    loadWorkspace().catch(fail).finally(()=>{restoring=false})
  })
  createInterface({input:worker.stdout}).on('line',line=>{
    if(line.startsWith('VIDU_START_ERROR=')){startupError=line.slice('VIDU_START_ERROR='.length);logLine(startupError);return}
    const match=line.match(/^VIDU_PORT=(\d+)$/)
    if(!match||opening){logLine(line);return}
    opening=true;origin='http://127.0.0.1:'+match[1]
    logLine('Backend announced its port')
    openApp().then(()=>{
      ready=true
      clearTimeout(deadline)
      logLine('Workspace ready')
    }).catch(error=>{logLine(String(error));fail(error)})
  })
}
async function loadWorkspace(){
  let timer
  try{
    const timeout=new Promise((_,reject)=>{
      timer=setTimeout(()=>reject(Error('本地引擎已响应，但工作区加载超时。请重启整合包。')),15000)
    })
    await Promise.race([win.loadURL(origin+'/open?key='+key),timeout])
    if(win.webContents.getURL()!==origin+'/')throw Error('未能进入本地工作区，请重启整合包。')
    // Never keep the startup file or session bootstrap URL in Back/Forward history.
    win.webContents.navigationHistory.clear()
  }finally{clearTimeout(timer)}
}
async function openApp(){
  for(let i=0;i<150&&!quitting;i++){
    let status
    try{
      const r=await fetch(origin+'/api/state',{signal:AbortSignal.timeout(1200)})
      status=r.status
      await r.body?.cancel()
    }catch{/* The worker binds its socket before the application is ready. */}
    if(status===401&&!quitting){
      await loadWorkspace()
      if(app.isPackaged){
        try{confirmBoot(process.resourcesPath,pkg.version)}catch{}
        if(!process.env.VIDU_TEST_HIDDEN){
          const check=()=>{if(updates.automatic)updates.check(true)}
          setTimeout(check,5000).unref()
          setInterval(check,6*60*60*1000).unref()
        }
      }
      return
    }
    await new Promise(resolve=>setTimeout(resolve,150))
  }
  throw Error('无法连接本机创作工作区')
}
app.on('before-quit',event=>{
  quitting=true
  if(!worker?.pid||worker.exitCode!==null||worker.signalCode!==null)return
  event.preventDefault()
  if(waitingForWorker)return
  waitingForWorker=true
  const timeout=setTimeout(()=>worker.kill(),8000)
  worker.once('exit',()=>{clearTimeout(timeout);app.quit()})
  const flush=win&&!win.isDestroyed()?win.webContents.executeJavaScript('window.vidu?.flushDraft()'):Promise.resolve()
  const deadline=new Promise(resolve=>setTimeout(resolve,1500).unref())
  Promise.race([flush,deadline]).catch(()=>{}).finally(()=>{
    if(!worker.stdin.destroyed)worker.stdin.end('quit\n')
  })
})
app.on('window-all-closed',()=>app.quit())
