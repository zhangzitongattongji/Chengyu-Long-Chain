import {renderTerminal} from './terminal-view.mjs';

export class TerminalApp {
  constructor({api,onRender=()=>{},onExit=()=>{},onExport=async()=>''}) {
    this.api=api;this.onRender=onRender;this.onExit=onExit;this.onExport=onExport;
    this.state={view:'game',game:null,meta:null,input:'',query:'',dictionary:null,selection:0,dictionarySelection:0,hints:[],busy:false,message:'',error:false,historyScroll:0};
  }
  draw(){this.onRender(this.state);}
  message(text,error=false){this.state.message=text;this.state.error=error;this.draw();}
  algorithms(){return this.state.meta?.algorithms||[
    {id:'alphabeta',name:'α-β 搜索',available:true},{id:'expectimax',name:'图核 Expectimax',available:true},
    {id:'gpn_mcts',name:'证明数 GPN-MCTS',available:true},{id:'gumbel',name:'Gumbel 图策略网络',available:false,reason:'未安装续航权重'},
  ];}
  dictionaries(){return this.state.meta?.dictionaries||[{id:'full',count:29502},{id:'tiny',count:0}];}
  async init(){await this.run(async()=>{await this.refresh();this.state.message='本地词库与算法已就绪，直接输入成语开始。';});}
  async refresh(){
    const [game,meta]=await Promise.all([this.api('/api/game'),this.api('/api/meta')]);
    if(this.state.game&&(this.state.game.id!==game.id||this.state.game.status!==game.status||JSON.stringify(this.state.game.history)!==JSON.stringify(game.history))){this.state.input='';this.state.historyScroll=0;}
    this.state.game=game;this.state.meta=meta;
  }
  async run(action){if(this.state.busy)return;this.state.busy=true;this.state.error=false;this.draw();try{await action();}catch(e){this.state.message=e.message;this.state.error=true;}finally{this.state.busy=false;this.draw();}}
  home(){this.state.view='game';this.state.message='';this.state.selection=0;this.draw();}
  async search(page=1){
    const size=Math.max(1,Math.min(20,Math.floor(((this.rows||32)-14)/3)));
    const query=encodeURIComponent(this.state.query);
    let sourcePage=Math.floor((page-1)*size/30)+1;
    let result=await this.api(`/api/dictionary?q=${query}&page=${sourcePage}`);
    page=Math.max(1,Math.min(page,Math.ceil(result.total/size)||1));
    const actualPage=Math.floor((page-1)*size/30)+1;
    if(actualPage!==result.page)result=await this.api(`/api/dictionary?q=${query}&page=${actualPage}`);
    const offset=(page-1)*size%30;let items=result.items.slice(offset,offset+size);
    if(items.length<size&&(actualPage*30)<result.total){const next=await this.api(`/api/dictionary?q=${query}&page=${actualPage+1}`);items=items.concat(next.items.slice(0,size-items.length));}
    this.state.dictionary={items,total:result.total,page,pageSize:size};this.state.message='PgUp/PgDn 翻页；Enter 重新查询。';
  }
  async handle(str='',key={}){
    const s=this.state,name=key.name;
    if(name==='f10'||(key.ctrl&&name==='c')){this.onExit();return;}
    if(s.busy)return;
    if(name==='escape'){this.home();return;}
    if(name==='f1'){s.view='help';this.draw();return;}
    if(name==='f2'){
      s.view='new';s.selection=Math.max(0,this.algorithms().findIndex(x=>x.id===s.game?.algorithm));
      s.dictionarySelection=Math.max(0,this.dictionaries().findIndex(x=>x.id===s.game?.dictionaryId));this.draw();return;
    }
    if(name==='f4'){s.view='dictionary';this.draw();return;}
    if(name==='f5'){s.view='settings';s.selection=0;this.draw();return;}
    if(name==='f6'){await this.run(async()=>{await this.refresh();s.message='已同步本机对局和算法状态。';});return;}
    if(name==='f7'){await this.run(async()=>{const file=await this.onExport(s.game);s.message=`已导出：${file}`;});return;}
    if(name==='f8'){if(s.game?.status==='playing'){s.view='resign';this.draw();}else this.message('本局已经结束。');return;}
    if(name==='f3'){
      if(s.game?.status!=='playing'){this.message('请先开启对局。');return;}
      await this.run(async()=>{const r=await this.api('/api/game/hint',{gameId:s.game.id,revision:s.game.revision});s.game.revision=r.revision;s.hints=r.hints;s.selection=0;s.view='hints';s.message='选择成语填入，再按 Enter 出招。';});return;
    }
    if(s.view==='new'){
      const algorithms=this.algorithms(),dictionaries=this.dictionaries();
      if(name==='up'||name==='left')s.selection=(s.selection+algorithms.length-1)%algorithms.length;
      else if(name==='down'||name==='right')s.selection=(s.selection+1)%algorithms.length;
      else if(['1','2','3','4'].includes(str))s.selection=Math.min(algorithms.length-1,Number(str)-1);
      else if(name==='tab')s.dictionarySelection=(s.dictionarySelection+1)%dictionaries.length;
      else if(name==='return')await this.run(async()=>{
        const algorithm=algorithms[s.selection];
        if(!algorithm.available)throw new Error(algorithm.reason||'该算法当前不可用。');
        s.game=await this.api('/api/game/new',{algorithm:algorithm.id,dictionaryId:dictionaries[s.dictionarySelection].id});
        s.input='';s.historyScroll=0;s.view='game';await this.refresh();s.message=s.game.message||'新对局已开始。';
      });
    }else if(s.view==='hints'){
      const count=s.hints.length;
      if(name==='up'&&count)s.selection=(s.selection+count-1)%count;
      else if(name==='down'&&count)s.selection=(s.selection+1)%count;
      else if(name==='return'&&count){s.input=s.hints[s.selection].word;s.view='game';s.message='已填入提示，按 Enter 确认出招。';}
    }else if(s.view==='resign'){
      if(name==='return')await this.run(async()=>{
        s.game=await this.api('/api/game/resign',{gameId:s.game.id,revision:s.game.revision});
        s.input='';
        s.message=s.game.message||'本局已结束。';
        s.view='game';
        await this.refresh();
      });
    }else if(s.view==='settings'){
      if(name==='up'||name==='down'||name==='left'||name==='right')s.selection=Math.max(0,Math.min(this.algorithms().length-1,s.selection+(name==='up'||name==='left'?-1:1)));
      else if(name==='return')this.home();
    }else if(s.view==='dictionary'){
      if(name==='return')await this.run(()=>this.search());
      else if(name==='pagedown')await this.run(()=>this.search((s.dictionary?.page||1)+1));
      else if(name==='pageup')await this.run(()=>this.search(Math.max(1,(s.dictionary?.page||1)-1)));
      else if(name==='backspace')s.query=[...s.query].slice(0,-1).join('');
      else if(key.ctrl&&name==='u')s.query='';
      else if(!key.ctrl&&!key.meta&&str&&!/[\x00-\x1f\x7f-\x9f]/.test(str))s.query=[...s.query+str].slice(0,30).join('');
    }else if(s.view==='game'&&s.game){
      if(name==='pageup')s.historyScroll=Math.min(s.game.history.length-1,s.historyScroll+3);
      else if(name==='pagedown')s.historyScroll=Math.max(0,s.historyScroll-3);
      else if(name==='return'&&s.game.status==='playing'&&s.input.trim())await this.run(async()=>{s.game=await this.api('/api/game/move',{word:s.input.trim(),gameId:s.game.id,revision:s.game.revision});s.input='';s.historyScroll=0;await this.refresh();s.message=s.game.message;});
      else if(name==='backspace')s.input=[...s.input].slice(0,-1).join('');
      else if(key.ctrl&&name==='u')s.input='';
      else if(!key.ctrl&&!key.meta&&str&&!/[\x00-\x1f\x7f-\x9f]/.test(str)&&s.game.status==='playing')s.input=[...s.input+str].slice(0,20).join('');
    }
    this.draw();
  }
  render(columns,rows){this.rows=rows;return renderTerminal(this.state,columns,rows);}
}
