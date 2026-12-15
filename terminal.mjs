import readline from 'node:readline';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {api,ensureService} from './terminal-client.mjs';
import {TerminalApp} from './terminal-app.mjs';
const ROOT=path.dirname(fileURLToPath(import.meta.url));
if(!process.stdin.isTTY||!process.stdout.isTTY){console.error('请双击“启动终端版”，或在交互式终端运行 node terminal.mjs。');process.exit(1);}
process.stdout.write('正在启动成语接龙续航版…\n');
try{await ensureService();}catch(error){console.error(error.message);process.exit(1);}
let exited=false;
function exit(){if(exited)return;exited=true;process.stdin.setRawMode(false);process.stdout.write('\x1b[0m\x1b[?25h\x1b[?2004l\x1b[?1049l');process.stdin.pause();process.exit(0);}
function exportGame(game) {
  const dir=path.join(ROOT,'exports');
  fs.mkdirSync(dir,{recursive:true});
  const name=`成语接龙-${new Date().toISOString().replace(/[:.]/g,'-')}.txt`;
  const lines=[
    '字有回响 · 成语接龙续航版',
    `算法：${game.algorithm}　词库：${game.dictionaryId}`,
    `已接步数：${Math.max(0,game.history.length-1)}　状态：${game.message||game.status}`,
    `rulesVersion：${game.rulesVersion}　vocabHash：${game.vocabHash}　revision：${game.revision}`,
    `实际决策：${JSON.stringify(game.lastDecision||null)}`,
    '',
    ...game.history.map((row,index)=>{
      const label=index===0?'开局':`第 ${index} 步 · ${row.actor==='player'?'你':'电脑'}`;
      return `${label}：${row.word}\n${row.explanation}`;
    }),
  ];
  fs.writeFileSync(path.join(dir,name),'\uFEFF'+lines.join('\r\n'),'utf8');
  return `exports/${name}`;
}
const app=new TerminalApp({
  api,
  onExit:exit,
  onRender:()=>{if(!exited)process.stdout.write(app.render(process.stdout.columns||100,process.stdout.rows||30).toANSI());},
  onExport:exportGame,
});
readline.emitKeypressEvents(process.stdin);process.stdin.setRawMode(true);process.stdin.resume();
process.stdout.write('\x1b]0;字有回响 · 成语接龙续航版\x07\x1b[?1049h\x1b[2J');
process.stdin.on('keypress',(str,key)=>{app.handle(str,key).catch(()=>app.message('操作未完成，请按 F6 刷新后重试。',true));});
process.stdout.on('resize',()=>app.draw());
process.on('SIGINT',exit);process.on('SIGTERM',exit);
process.on('uncaughtException',()=>{process.stdout.write('\x1b[0m\x1b[?25h\x1b[?1049l');console.error('终端界面遇到错误，请重新打开。');process.exit(1);});
await app.init();
setInterval(async()=>{if(exited||app.state.busy)return;try{const before=JSON.stringify([app.state.game,app.state.meta]);await app.refresh();if(before!==JSON.stringify([app.state.game,app.state.meta]))app.draw();}catch{}},10000).unref();
