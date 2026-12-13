'use strict'
// Run with node --test tests/test_desktop_boot.cjs. No Electron, GPU or network required.
const test=require('node:test')
const assert=require('node:assert/strict')
const {EventEmitter}=require('node:events')
const {PassThrough}=require('node:stream')
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm')
const {pathToFileURL}=require('node:url')
const root=path.resolve(__dirname,'../desktop')
const turn=()=>new Promise(resolve=>setImmediate(resolve))

async function boot(mode='normal'){
  const state={loads:0,clears:0,errors:[],logs:[],timers:new Map()}
  const noOp=()=>{}
  const worker=Object.assign(new EventEmitter(),{stdout:new PassThrough(),stderr:new PassThrough(),stdin:new PassThrough()})
  const app=Object.assign(new EventEmitter(),{setPath:noOp,setAppUserModelId:noOp,requestSingleInstanceLock:()=>true,
    whenReady:()=>Promise.resolve(),quit:()=>{state.quit=true}})
  class Window extends EventEmitter{
    constructor(){
      super()
      state.win=this
      this.webContents=Object.assign(new EventEmitter(),{getURL:()=>state.url,setWindowOpenHandler:noOp,
        navigationHistory:{clear:()=>{state.clears++}}})
    }
    async loadFile(p){state.splash=state.url=pathToFileURL(p).href}
    async loadURL(url){
      state.loads++
      assert.match(url,/^http:\/\/127\.0\.0\.1:3001\/open\?key=[0-9a-f]+$/)
      if(mode==='hang')return new Promise(()=>{})
      state.url=mode==='wrong'?state.splash:'http://127.0.0.1:3001/'
      this.webContents.emit('did-finish-load')
    }
  }
  const mocks={electron:{app,BrowserWindow:Window,Menu:{setApplicationMenu:noOp},ipcMain:{on:noOp,handle:noOp},
      dialog:{showErrorBox:(_,message)=>state.errors.push(message)},
      session:{defaultSession:{setPermissionCheckHandler:noOp,setPermissionRequestHandler:noOp}}},
    './updates':{Updates:class{}},'./social':{},'./package.json':{version:'test'},
    'node:fs':{mkdirSync:noOp,existsSync:()=>false,createWriteStream:()=>({on:noOp,write:s=>state.logs.push(s)})},
    'node:child_process':{spawn:()=>worker}}
  vm.runInNewContext(fs.readFileSync(path.join(root,'main.js'),'utf8'),{
    process:{env:{}},__dirname:root,require:id=>mocks[id]||require(id),URL,AbortSignal,
    fetch:async()=>({status:401}),setTimeout(fn,ms){const handle={fn,unref:noOp};state.timers.set(ms,handle);return handle},
    clearTimeout(h){for(const [ms,t] of state.timers)if(h===t)state.timers.delete(ms)}
  })
  await turn()
  worker.stdout.write('VIDU_PORT=3001\n')
  await turn()
  return state
}

test('clear splash history, recover on return and keep one backend', async()=>{
  const s=await boot()
  assert.equal(s.clears,1)
  assert.equal(s.timers.size,0)
  s.url=s.splash
  s.win.webContents.emit('did-finish-load')
  await turn()
  assert.equal(s.url,'http://127.0.0.1:3001/')
  assert.equal(s.loads,2)
  assert.equal(s.clears,2)
  assert.equal(s.timers.size,0)
  assert.deepEqual(s.errors,[])
  assert.doesNotMatch(s.logs.join(''),/key=|[a-f0-9]{64}/)
})
test('a hung navigation fails even after the backend announces a port',async()=>{
  const s=await boot('hang')
  s.timers.get(15000).fn()
  await turn()
  assert.equal(s.quit,true)
  assert.match(s.errors[0],/加载超时/)
})
test('an unexpected redirect never counts as a completed startup',async()=>{
  const s=await boot('wrong')
  assert.equal(s.quit,true)
  assert.equal(s.clears,0)
  assert.match(s.errors[0],/未能进入/)
})
