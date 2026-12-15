// 无第三方依赖的全屏字符画布。中文按双列处理，组合字符按零列处理。
export const colors = {bg:'#102723',panel:'#16342d',text:'#edf4e8',muted:'#9eb9aa',green:'#a4d4af',gold:'#e9c986',red:'#ef9e8f',line:'#486b59'};
export function safeText(value) { return String(value ?? '').replace(/[\x00-\x1f\x7f-\x9f]/g,' '); }
export function charWidth(char) {
  if (/\p{Mark}/u.test(char)) return 0;
  const n=char.codePointAt(0);
  return n>=0x1100 && (n<=0x115f || n===0x2329 || n===0x232a || (n>=0x2e80&&n<=0xa4cf) || (n>=0xac00&&n<=0xd7a3) || (n>=0xf900&&n<=0xfaff) || (n>=0xfe10&&n<=0xfe6f) || (n>=0xff01&&n<=0xff60) || (n>=0xffe0&&n<=0xffe6) || n>=0x1f300) ? 2 : 1;
}
export function width(text) { return [...safeText(text)].reduce((n,c)=>n+charWidth(c),0); }
export function fit(text,limit) {
  let result='',used=0;
  for(const char of safeText(text)) {const w=charWidth(char);if(used+w>limit)break;result+=char;used+=w;}
  return result;
}
export function wrap(text,limit) {
  if(limit<1)return [];
  const lines=[];let line='',used=0;
  for(const char of safeText(text)) { const w=charWidth(char);if(used+w>limit){lines.push(line);line='';used=0;}line+=char;used+=w; }
  if(line)lines.push(line);return lines;
}
function rgb(hex,background=false) { const n=parseInt(hex.slice(1),16);return `\x1b[${background?48:38};2;${n>>16};${n>>8&255};${n&255}m`; }
export class Screen {
  constructor(columns=100,rows=32) {this.cols=Math.max(1,columns-1);this.rows=Math.max(1,rows);this.cells=Array.from({length:this.rows},()=>Array.from({length:this.cols},()=>({c:' ',fg:colors.text,bg:colors.bg})));this.cursor=null;}
  text(x,y,text,fg=colors.text,bg=colors.bg) {
    if(y<0||y>=this.rows)return;
    for(const c of safeText(text)) {const w=charWidth(c);if(w===0){if(x>0&&this.cells[y][x-1])this.cells[y][x-1].c+=c;continue;}if(x>=this.cols)break;if(x>=0&&x+w<=this.cols){this.cells[y][x]={c,fg,bg};if(w===2)this.cells[y][x+1]={c:'',fg,bg};}x+=w;}
  }
  center(y,text,fg=colors.text,bg=colors.bg,left=0,span=this.cols) {this.text(left+Math.max(0,Math.floor((span-width(text))/2)),y,fit(text,span),fg,bg);}
  box(x,y,w,h,title='',fill=colors.panel) {
    if(w<4||h<3)return;
    for(let row=y;row<y+h;row++)this.text(x,row,' '.repeat(w),colors.text,fill);
    this.text(x,y,'╭'+'─'.repeat(w-2)+'╮',colors.line,fill);this.text(x,y+h-1,'╰'+'─'.repeat(w-2)+'╯',colors.line,fill);
    for(let row=y+1;row<y+h-1;row++){this.text(x,row,'│',colors.line,fill);this.text(x+w-1,row,'│',colors.line,fill);}
    if(title)this.text(x+2,y,' '+fit(title,w-6)+' ',colors.gold,fill);
  }
  paragraph(x,y,text,limit,maxLines=3,fg=colors.muted,bg=colors.panel) {wrap(text,limit).slice(0,maxLines).forEach((line,i)=>this.text(x,y+i,line,fg,bg));}
  toANSI() {
    let out='\x1b[?25l';let prev='';
    for(let row=0;row<this.rows;row++) {out+=`\x1b[${row+1};1H`;for(const cell of this.cells[row]) {if(cell.c==='')continue;const style=cell.fg+cell.bg;if(style!==prev){out+=rgb(cell.fg)+rgb(cell.bg,true);prev=style;}out+=cell.c;}}
    out+='\x1b[0m';if(this.cursor)out+=`\x1b[${this.cursor.y+1};${this.cursor.x+1}H\x1b[?25h`;return out;
  }
  plain() {return this.cells.map(row=>row.map(x=>x.c).join('')).join('\n');}
}
