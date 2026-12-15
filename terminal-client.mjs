import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { APP_PORT, APP_VERSION } from './config.mjs';
const ROOT=path.dirname(fileURLToPath(import.meta.url));
export const PORT=Number(process.env.CHENGYU_PORT||APP_PORT);
export const BASE=`http://127.0.0.1:${PORT}`;
export async function api(route,body) {
  let response;
  try {response=await fetch(BASE+route,{method:body===undefined?'GET':'POST',headers:body===undefined?{}:{'Content-Type':'application/json'},...(body===undefined?{}:{body:JSON.stringify(body)}),signal:AbortSignal.timeout(35000)});}
  catch(error) {throw new Error(error.name==='TimeoutError'?'请求超时，请按 F6 刷新对局。':'连接不到本机服务，请重新打开应用。');}
  const result=await response.json();if(!response.ok)throw new Error(result.error||'操作未完成');return result;
}
export async function ensureService() {
  if(!Number.isInteger(PORT)||PORT<1024||PORT>65535)throw new Error('端口设置无效。');
  try { const r=await fetch(BASE+'/api/health',{signal:AbortSignal.timeout(800)});const h=await r.json();if(h.app==='chengyu-relay'&&h.version===APP_VERSION)return;throw new Error('port occupied'); }
  catch(error) {if(error.message==='port occupied')throw new Error('本地端口已被其他程序占用。');}
  const local=path.join(ROOT,'.local');fs.mkdirSync(local,{recursive:true});
  const out=fs.openSync(path.join(local,'server.stdout.log'),'a');const err=fs.openSync(path.join(local,'server.stderr.log'),'a');
  let spawnError;
  try {const child=spawn(process.execPath,[path.join(ROOT,'server.mjs')],{cwd:ROOT,detached:true,windowsHide:true,stdio:['ignore',out,err]});child.on('error',error=>{spawnError=error;});child.unref();}finally{fs.closeSync(out);fs.closeSync(err);}
  for(let i=0;i<35;i++){if(spawnError)break;await new Promise(resolve=>setTimeout(resolve,250));try{const h=await api('/api/health');if(h.app==='chengyu-relay'&&h.version===APP_VERSION)return;}catch{}}
  throw new Error('本机服务未能启动，请查看 .local/server.stderr.log。');
}
