import test from 'node:test';
import assert from 'node:assert/strict';
import {TerminalApp} from '../terminal-app.mjs';
import {Screen,width,fit,wrap,safeText} from '../terminal-screen.mjs';
import fs from 'node:fs';

const rows=JSON.parse(fs.readFileSync(new URL('../data/idioms.json',import.meta.url),'utf8'));
const item=word=>rows.find(x=>x.word===word);
function fixture(){
 let game={id:'g1',schemaVersion:2,algorithm:'alphabeta',dictionaryId:'full',vocabHash:'v',rulesVersion:'idiom-chain-v1',revision:0,status:'playing',turn:'player',requiredChar:'意',history:[{...item('一心一意'),actor:'opening'}],playerMoves:0,hintsUsed:0,lastDecision:null};
 const algorithms=[{id:'alphabeta',name:'α-β 搜索',available:true,description:'迭代加深'},{id:'expectimax',name:'图核 Expectimax',available:true,description:'图核期望'},{id:'gpn_mcts',name:'证明数 GPN-MCTS',available:true,description:'证明数界'},{id:'gumbel',name:'Gumbel 图策略网络',available:false,status:'missing_weights',reason:'未训练／未安装权重，暂不可用'}];
 const calls=[];let exited=false;
 const api=async(route,body)=>{
  calls.push({route,body});
  if(route==='/api/game')return structuredClone(game);
  if(route==='/api/meta')return {dictionarySize:game.dictionaryId==='full'?29502:512,algorithms,dictionaries:[{id:'full',count:29502},{id:'tiny',count:512}],stats:{games:0,totalSteps:0,bestChain:0,averageSteps:0}};
  if(route==='/api/game/hint'){assert.equal(body.revision,game.revision);game.revision++;return {hints:[item('意气风发'),item('意味深长')],revision:game.revision};}
  if(route==='/api/game/move'){
   assert.equal(body.revision,game.revision);if(body.word!=='意气风发')throw new Error('测试拒绝该出招');
   game.history.push({...item('意气风发'),actor:'player'},{...item('发扬光大'),actor:'computer'});game.playerMoves++;game.revision+=2;game.requiredChar='大';game.lastDecision={executedAlgorithm:game.algorithm,elapsedMs:2,stats:{completedDepth:2,nodes:8,cutoffs:1},reason:'测试决策'};return structuredClone(game);
  }
  if(route==='/api/game/new'){assert.ok(body.algorithm);game={...game,id:'g2',algorithm:body.algorithm,dictionaryId:body.dictionaryId,revision:0,status:'playing',turn:'player',endReason:null,message:'',history:[{...item('一心一意'),actor:'opening'}],requiredChar:'意',playerMoves:0,lastDecision:null};return structuredClone(game);}
  if(route==='/api/game/resign'){assert.equal(body.revision,game.revision);game.status='finished';game.endReason='stopped';game.turn='finished';game.revision++;game.message='已主动结束，共接 '+(game.history.length-1)+' 步。';return structuredClone(game);}
  if(route.startsWith('/api/dictionary')){const url=new URL(route,'http://localhost'),q=url.searchParams.get('q')||'',page=Number(url.searchParams.get('page')||1),list=q?rows.filter(x=>x.word.includes(q)):rows;return {items:list.slice((page-1)*30,page*30),total:list.length,page,pageSize:30};}
  throw new Error('测试未实现的接口 '+route);
 };
 const app=new TerminalApp({api,onExit:()=>{exited=true;}});return {app,calls,get exited(){return exited;}};
}

test('字符画布正确处理中文、拼音组合符、宽度与控制符',()=>{assert.equal(width('成语AB'),6);assert.equal(width('a\u0301'),1);assert.equal(fit('成语接龙',5),'成语');assert.deepEqual(wrap('成语接龙',4),['成语','接龙']);assert.ok(!safeText('\x1b[31m').includes('\x1b'));const s=new Screen(80,24);s.text(0,0,'成语');assert.equal(s.cells[0][1].c,'');assert.match(s.toANSI(),/\x1b\[48;2;/);assert.equal(s.plain().split('\n').length,24);});
test('终端中文输入、退格和带 revision 出招完成一轮',async()=>{const {app,calls}=fixture();await app.init();await app.handle('意气风发',{name:undefined});assert.equal(app.state.input,'意气风发');await app.handle('',{name:'backspace'});assert.equal(app.state.input,'意气风');await app.handle('发',{});await app.handle('',{name:'return'});assert.equal(app.state.game.history[1].word,'意气风发');assert.equal(app.state.game.history.length,3);assert.equal(app.state.input,'');assert.equal(calls.find(x=>x.route==='/api/game/move').body.revision,0);});
test('终端排除开局词，并显示主动结束前的步数',async()=>{
 const {app,calls}=fixture();
 await app.init();
 assert.match(app.render(74,23).plain(),/已接 0 步/);
 await app.handle('意气风发',{});
 await app.handle('',{name:'return'});
 assert.match(app.render(74,23).plain(),/已接 2 步/);
 await app.handle('',{name:'f8'});
 assert.match(app.render(110,34).plain(),/步数不计入平均和最长纪录/);
 await app.handle('',{name:'return'});
 assert.equal(app.state.game.endReason,'stopped');
 assert.match(app.render(110,34).plain(),/已主动结束，共接 2 步/);
 assert.equal(app.state.meta.stats.games,0);
 await app.handle('',{name:'f3'});
 assert.ok(!calls.some(({route})=>route==='/api/game/hint'));
});
test('非法出招显示说明且不消耗回合',async()=>{const {app}=fixture();await app.init();await app.handle('测试',{});await app.handle('',{name:'return'});assert.equal(app.state.error,true);assert.equal(app.state.game.history.length,1);assert.equal(app.state.input,'测试');});
test('快捷键提示只填入并同步新 revision',async()=>{const {app,calls}=fixture();await app.init();await app.handle('',{name:'f3'});assert.equal(app.state.view,'hints');assert.equal(app.state.game.revision,1);await app.handle('',{name:'down'});await app.handle('',{name:'return'});assert.equal(app.state.input,'意味深长');assert.equal(app.state.view,'game');assert.ok(!calls.some(x=>x.route==='/api/game/move'));});
test('F5 显示本地四算法和 D 未训练状态，不出现密钥界面',async()=>{const {app,calls}=fixture();await app.init();await app.handle('',{name:'f5'});const screen=app.render(110,34).plain();assert.match(screen,/Gumbel/);assert.match(screen,/未训练/);assert.ok(!screen.includes('API Key'));assert.ok(!calls.some(x=>x.route==='/api/settings'));});
test('新局数字选择不直接确认，Enter 才提交 gpn_mcts',async()=>{const {app,calls}=fixture();await app.init();await app.handle('',{name:'f2'});await app.handle('3',{});assert.ok(!calls.some(x=>x.route==='/api/game/new'));await app.handle('',{name:'return'});assert.equal(app.state.game.algorithm,'gpn_mcts');assert.equal(app.state.view,'game');});
test('不可用 Gumbel 可聚焦但不能开局，Tab 可切换小词库',async()=>{const {app,calls}=fixture();await app.init();await app.handle('',{name:'f2'});await app.handle('4',{});await app.handle('',{name:'return'});assert.equal(app.state.view,'new');assert.ok(!calls.some(x=>x.route==='/api/game/new'));await app.handle('2',{});await app.handle('',{name:'tab'});await app.handle('',{name:'return'});assert.equal(app.state.game.algorithm,'expectimax');assert.equal(app.state.game.dictionaryId,'tiny');});
test('词典按可见行数分页，不会漏掉后台分页边界的词条',async()=>{const {app}=fixture();await app.init();app.render(110,35);app.state.query='';await app.search(5);const result=app.state.dictionary;assert.equal(result.pageSize,7);assert.deepEqual(result.items.map(x=>x.word),rows.slice(28,35).map(x=>x.word));await app.search(6);assert.deepEqual(app.state.dictionary.items.map(x=>x.word),rows.slice(35,42).map(x=>x.word));});
test('四种窗口尺寸和全部页面均可绘制，第四项不与底部重叠',async()=>{const {app}=fixture();await app.init();for(const [cols,rows] of [[74,23],[80,24],[110,34],[160,45]])for(const view of ['game','help','new','hints','dictionary','settings','resign']){app.state.view=view;const s=app.render(cols,rows);assert.equal(s.rows,rows);assert.ok(s.cells.every(row=>row.length===cols-1));if(view==='new'){const plain=s.plain();assert.match(plain,/Gumbel/);assert.match(plain,/Tab/);}}assert.match(app.render(60,20).plain(),/请把窗口拉大/);});
