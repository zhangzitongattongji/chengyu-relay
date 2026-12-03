import {Screen,colors as c,fit,width} from './terminal-screen.mjs';

const fallbackNames={alphabeta:'α-β 搜索',mcts:'UCT-MCTS',hybrid:'MCTS-Minimax',klent:'KLENT'};
const algorithmName=(state,id)=>state.meta?.algorithms?.find(x=>x.id===id)?.name||fallbackNames[id]||id;
function decisionText(decision){
  if(!decision)return '算法出招后显示真实统计；截断估计不等于证明胜负。';
  const s=decision.stats||{},parts=[];
  if(Number.isFinite(s.completedDepth))parts.push(`完成深度 ${s.completedDepth}`);
  if(Number.isFinite(s.nodes))parts.push(`节点 ${s.nodes}`);
  if(Number.isFinite(s.cutoffs))parts.push(`剪枝 ${s.cutoffs}`);
  if(Number.isFinite(s.simulations))parts.push(`模拟 ${s.simulations}`);
  if(Number.isFinite(s.tacticalChecks))parts.push(`战术检查 ${s.tacticalChecks}`);
  if(decision.modelId)parts.push(`模型 ${decision.modelId}`);
  return parts.join(' · ')||decision.executedAlgorithm||'本地决策';
}

export function renderTerminal(state,columns=110,rows=32) {
  const s=new Screen(columns,rows),W=s.cols,H=s.rows;
  if(W<73||H<23){s.center(2,'成语接龙 · 请把窗口拉大',c.gold);s.center(4,'建议至少 74 列 × 23 行',c.text);s.center(6,'F10 退出；拉大后自动恢复',c.muted);return s;}
  s.text(2,0,'字 有 回 响  /  成语接龙',c.gold);
  const mode=state.game?`${algorithmName(state,state.game.algorithm)} · ${state.game.dictionaryId}`:'本地四算法 · 离线';
  s.text(Math.max(35,W-width(mode)-2),0,fit(mode,W-37),c.green);
  s.text(2,2,'F1 帮助   F2 新局   F3 提示   F4 词典   F5 算法状态',c.muted);
  s.text(2,3,'F6 刷新   F7 导出   F8 认输   F10 退出   Esc 返回',c.muted);
  const message=state.busy?'正在后台计算，健康查询仍可响应…':state.message||'以字会友，落子有因。';
  s.text(2,H-2,fit(message,W-4),state.error?c.red:c.gold);
  s.text(2,H-1,fit(state.view==='game'?'直接输入成语 · Enter 出招 · Backspace 删除 · PgUp/PgDn 翻历史':'方向键选择 · Enter 确认 · Esc 返回对局',W-4),c.muted);
  if(!state.game){s.box(2,5,W-4,H-8,'准备中');s.center(9,'正在打开本地词库…',c.green,c.panel,3,W-6);return s;}
  const game=state.game;
  if(state.view==='game'){
    const side=W>=100?32:0,left=W-4-(side?side+2:0),x=2;
    const last=game.history.at(-1),playing=game.status==='playing';
    s.box(x,5,left,8,`${last.actor==='opening'?'开局成语':last.actor==='computer'?'算法出招':'你的出招'} · ${algorithmName(state,game.algorithm)}`);
    s.center(7,last.word.split('').join('   '),c.gold,c.panel,x+1,left-2);
    s.center(8,fit(last.pinyin,left-6),c.muted,c.panel,x+1,left-2);
    s.paragraph(x+3,9,last.explanation,left-6,2,c.text);
    s.text(x+3,11,fit(playing?`轮到你：以「${game.requiredChar}」开头`:(game.status==='won'?'本局获胜！':game.status==='lost'?'本局结束':'历史对局已结束'),left-6),playing?c.green:c.gold,c.panel);
    const historyH=H-20;
    s.box(x,14,left,historyH,'接龙轨迹');
    const show=Math.max(1,historyH-2),end=Math.max(show,game.history.length-state.historyScroll),list=game.history.slice(Math.max(0,end-show),end);
    list.forEach((row,i)=>{const actor=row.actor==='opening'?'起':row.actor==='player'?'你':'机';s.text(x+2,15+i,fit(`${String(Math.max(0,end-show)+i).padStart(2,'0')}  ${actor}  ${row.word}  ${row.explanation}`,left-4),row.actor==='player'?c.gold:c.text,c.panel);});
    s.box(x,H-6,left,4,playing?'输入你的成语':'本局已结束');
    const input=playing?state.input:'按 F2 开始新的一局';s.text(x+2,H-4,'› '+fit(input,left-7),c.text,c.panel);
    if(playing&&!state.busy)s.cursor={x:Math.min(x+4+width(input),x+left-3),y:H-4};
    if(side){
      const sx=x+left+2;s.box(sx,5,side,H-11,'对局手记');
      s.text(sx+3,7,'你  vs  本地算法',c.gold,c.panel);
      s.text(sx+3,9,`你的出招   ${game.playerMoves}`,c.text,c.panel);
      s.text(sx+3,10,`接龙长度   ${game.history.length}`,c.text,c.panel);
      s.text(sx+3,11,`局面版本   ${game.revision}`,c.muted,c.panel);
      s.text(sx+3,13,`完成 ${state.meta.stats.games} 局  胜 ${state.meta.stats.wins} 局`,c.muted,c.panel);
      s.text(sx+3,15,fit(decisionText(game.lastDecision),side-6),c.green,c.panel);
      s.paragraph(sx+3,17,game.lastDecision?.reason||'A/B/C 在 worker 搜索；D 使用本地模型。',side-6,Math.max(1,H-24));
      s.text(sx+3,H-8,`${game.dictionaryId} · ${state.meta.dictionarySize.toLocaleString()} 条`,c.muted,c.panel);
    }
    return s;
  }
  const title={help:'玩法与快捷键',new:'开启新对局',hints:'给你一点灵感',dictionary:'成语词典',settings:'本地算法与模型状态',resign:'确认认输'}[state.view]||'成语接龙';
  s.box(2,5,W-4,H-8,title);
  const line=(y,text,selected=false)=>s.text(5,y,fit((selected?'› ':'  ')+text,W-10),selected?c.gold:c.text,c.panel);
  if(state.view==='help'){
    const lines=['四字成语首尾同字，本局不可重复；无合法动作的一方输。','开局词属于 used 状态，但不计为任何一方的一次出招。','F2：四项算法，1/2/3/4 或方向键选择，Tab 换词库，Enter 确认。','α-β：迭代加深；MCTS：UCT；混合版：新节点 2 ply 战术检查。','KLENT 未安装兼容权重时不可开局，不会用随机或其他算法替代。','F3 提示只填入；F4 查词；F7 导出含算法、词库和实际统计。','四种对局算法均不调用外部大模型；旧在线设置不影响出招。','两个界面共用对局；旧 revision 和重复提交会被拒绝。'];
    lines.slice(0,H-10).forEach((v,i)=>line(7+i,v));
  }else if(state.view==='new'){
    line(7,'算法与词库只在新局切换；不可用算法可查看原因，但不能确认。');
    const algorithms=state.meta?.algorithms||[];
    algorithms.forEach((item,i)=>line(9+i*2,`${i+1}. ${item.name}${item.available?'':' · 不可用：'+(item.reason||item.status)}`,state.selection===i));
    const dictionaries=state.meta?.dictionaries||[],selected=dictionaries[state.dictionarySelection];
    line(17,`词库：${selected?.id||'full'} · ${Number(selected?.count||0).toLocaleString()} 条  [Tab 切换]`);
    line(H-4,'↑↓ 或 1/2/3/4 选择，Enter 开局，Esc 取消。');
  }else if(state.view==='hints'){
    line(7,`当前需要以「${game.requiredChar}」开头；选择后填入，尚不出招。`);
    state.hints.forEach((item,i)=>{line(10+i*3,item.word+'  '+item.pinyin,state.selection===i);s.text(9,11+i*3,fit(item.explanation,W-15),c.muted,c.panel);});
  }else if(state.view==='dictionary'){
    line(7,'查询：'+state.query,true);s.cursor={x:Math.min(13+width(state.query),W-5),y:7};
    const result=state.dictionary;
    if(result){line(9,`${game.dictionaryId} · 共 ${result.total} 条 · 第 ${result.page} / ${Math.max(1,Math.ceil(result.total/result.pageSize))} 页`);const n=Math.max(1,Math.floor((H-14)/3));result.items.slice(0,n).forEach((item,i)=>{line(11+i*3,item.word+'   '+item.pinyin);s.text(7,12+i*3,fit(item.explanation,W-13),c.muted,c.panel);});}
    else line(10,'输入成语或其中一个汉字，按 Enter 搜索。');
  }else if(state.view==='settings'){
    const algorithms=state.meta?.algorithms||[];
    algorithms.forEach((item,i)=>{line(7+i*3,`${item.name} · ${item.available?'可用':'不可用'}`,state.selection===i);s.text(9,8+i*3,fit(item.available?(item.description||item.status):(item.reason||item.status),W-14),c.muted,c.panel);});
    line(H-4,'在线大模型出招已禁用；Enter 或 Esc 返回。');
  }else if(state.view==='resign'){
    line(9,'认输将结束本局，并记入胜负统计。');line(12,'Enter 确认   /   Esc 取消',true);
  }
  return s;
}
