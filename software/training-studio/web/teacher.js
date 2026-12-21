'use strict';
const $ = id => document.getElementById(id);
const form = $('settings'), field = name => form.elements.namedItem(name);
const esc = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const drillName = {dribble:'定向运球',shot:'定向射门',combined:'运球后射门'};
const token = document.querySelector('meta[name=teacher]').content;
const defs = [
 ['iterations','新增轮数',80,1,10000],['count','并行环境',32,4,128],
 ['lr','初始学习率',.0003,.00001,.01],['interval','保存间隔（轮）',25,1,500],
 ['ball_tracking','球速与方向',9,0,50],['ball_control','移动控球',5,0,20],
 ['upright','身体平衡',2,.1,10],['effort','关节速度代价',.001,0,.1],['shot','定向出球',12,0,50]
];
defs.forEach(([name,text,value,min,max],i)=>{
 $(i<4?'params':'weights').insertAdjacentHTML('beforeend',`<label>${text}<input name="${name}" type="number" required min="${min}" max="${max}" step="${i<4 && name!='lr'?1:'any'}" value="${value}"></label>`);
});
let runs=[],points=[],current,signature='',lastJob='',viewing=false,initial=true,reportList=[],busy=false,polling=false;
const percent=v=>v==null?'—':(100*v).toFixed(1)+'%';
const date=id=>id.replace(/^(....)(..)(..)_(..)(..).*/, '$1-$2-$3 $4:$5');
function note(s=''){$('notice').textContent=s;$('notice').hidden=!s}
function desc(key){
 if(key==='base')return '纯步行';
 const [id,num]=key.split(':'),r=runs.find(a=>a.id===id);
 return (r?.name||id)+' · '+(+num+1)+' 轮';
}
function hint(){
 $('hint').textContent={dribble:'向目标方向行进，并把球保持在脚边或前进路线上。',shot:'目标出球速度 0.8 m/s，按方向和速度评估，不统计进球。',combined:'先运球 1.5 秒，再切换到定向射门。按出球速度和方向评估。'}[$('drill').value];
 field('shot').parentElement.hidden=$('drill').value==='dribble';
 $('start').textContent=$('parent').value?'从检查点续训':'开始新训练';
}
function opts(){
 const options=runs.filter(r=>r.nums.length).map(r=>`<optgroup label="${esc(r.name)} · ${date(r.id)}">${[...r.nums].reverse().map(n=>`<option value="${r.id}:${n}">${esc(desc(r.id+':'+n))}</option>`).join('')}</optgroup>`).join('');
 for(const [id,extra] of [['parent','<option value="">从零训练修正网络</option>'],['model',''],['other','<option value="base">纯步行</option>']]){
  const el=$(id),saved=el.value;el.innerHTML=extra+options;
  if(!initial && [...el.options].some(o=>o.value===saved))el.value=saved;
 }
 const preferred=runs.find(r=>r.id==="20261220_113437")||runs.find(r=>r.nums.length);
 if(initial && preferred)$('model').value=$('parent').value=preferred.id+':'+preferred.nums.at(-1);
 $('runs').innerHTML=runs.map((r,i)=>`<div class="line run"><div><b>${esc(r.name)}</b><p>${date(r.id)} · ${drillName[r.config.drill]||'定向运球'} · ${r.nums.length?'第 '+(r.nums.at(-1)+1)+' 轮':'暂无检查点'}</p></div><span class="spacer"></span><button data-view="${i}">查看</button><button data-load="${i}" ${r.nums.length?'':'disabled'}>续训</button></div>`).join('');
 hint();
}
function renderReport(r){
 $('video').hidden=!r?.video;
 if(r?.video)$('video').src='/video/'+r.video;
 if(!r?.rows){$('report').innerHTML='';return}
 const shooting=r.drill!=='dribble';
 const seconds=r.seconds??3;
 const meter=!shooting && r.rows.every(row=>row.controlledCm!=null);
 $('report').innerHTML=`<p>${drillName[r.drill]} · 种子 ${r.seed} · ${r.rows[0].n} 个开局 × ${seconds} 秒</p><table><thead><tr><th>模型</th><th>完成</th><th>触球</th><th>重复触球</th><th>推进</th><th>跟踪分</th>${meter?'<th>控球推进</th><th>控球推进达 1 米</th>':''}${shooting?'<th>达标出球</th>':''}</tr></thead><tbody>${r.rows.map((x,i)=>`<tr><td>${i?'B':'A'} · ${esc(desc(x.key))}</td><td>${x.survived}</td><td>${x.touch}</td><td>${x.repeat}</td><td>${x.cm} cm</td><td>${x.tracking.toFixed(4)}</td>${meter?'<td>'+x.controlledCm+' cm</td><td>'+x.meter+'</td>':''}${shooting?'<td>'+x.shots+'</td>':''}</tr>`).join('')}</tbody></table><p>次数按开局统计。重复触球间隔需超过 0.1 秒。推进为沿目标方向的平均位移。${meter?'控球推进只统计身体向前移动且球处在可控范围内的球位移。':''}${shooting?'射门阶段球速矢量误差低于 0.32 m/s 即达标。':''}</p>`;
}
function plot(){
 const c=$('chart'), ctx=c.getContext('2d'),w=c.clientWidth,h=c.clientHeight,ratio=devicePixelRatio||1;
 c.width=w*ratio;c.height=h*ratio;ctx.scale(ratio,ratio);
 const key=$('metric').value, rows=points.filter(p=>Number.isFinite(p[key]));
 ctx.font='12px system-ui';ctx.fillStyle='#718089';c.onmousemove=null;$('tip').style.display='none';
 if(!rows.length){ctx.fillText('等待该指标的数据，触球率与跌倒率需要完整回合。',10,95);return}
 const vals=rows.map(r=>r[key]),lo=Math.min(...vals),hi=Math.max(...vals),pad=(hi-lo)*.1||.5;
 const x=i=>52+(w-73)*i/Math.max(rows.length-1,1),y=v=>12+(h-44)*(hi+pad-v)/(hi-lo+2*pad);
 const fmt=v=>['fall','touch'].includes(key)?percent(v):v.toFixed(key==='speed'?0:2);
 for(let i=0;i<5;i++){
  const v=hi+pad-i*(hi-lo+2*pad)/4;ctx.fillText(fmt(v),0,y(v)+4);
  ctx.strokeStyle='#e6ebed';ctx.beginPath();ctx.moveTo(51,y(v));ctx.lineTo(w-14,y(v));ctx.stroke();
 }
 ctx.beginPath();vals.forEach((v,i)=>ctx.lineTo(x(i),y(v)));ctx.strokeStyle='#00866d';ctx.lineWidth=2;ctx.stroke();
 ctx.lineTo(x(vals.length-1),h-32);ctx.lineTo(x(0),h-32);ctx.closePath();
 const gradient=ctx.createLinearGradient(0,0,0,h);gradient.addColorStop(0,'#00ab8338');gradient.addColorStop(1,'#00ab8300');ctx.fillStyle=gradient;ctx.fill();
 ctx.fillStyle='#007e68';ctx.beginPath();ctx.arc(x(vals.length-1),y(hi===lo?hi:vals.at(-1)),4,0,7);ctx.fill();
 ctx.fillStyle='#718089';ctx.textAlign='center';
 const ticks=Math.min(rows.length,Math.max(2,Math.floor(w/85)));
 for(let t=0;t<ticks;t++){const i=Math.round(t*(rows.length-1)/Math.max(1,ticks-1));ctx.fillText(rows[i].i,x(i),h-7)}
 c.onmousemove=e=>{
  const i=Math.max(0,Math.min(rows.length-1,Math.round((e.offsetX-52)/(w-73)*(rows.length-1))));
  $('tip').textContent='第 '+rows[i].i+' 轮 · '+fmt(vals[i]);
  Object.assign($('tip').style,{display:'block',left:Math.min(x(i),w-148)+'px',top:Math.max(0,y(vals[i])-36)+'px'});
 };
 c.onmouseleave=()=>$('tip').style.display='none';
}
function monitor(title,sub,phase,data,live=false){
 $('title').textContent=title;$('phase').textContent=phase;$('log').textContent=data.tail||'历史训练指标来自 TensorBoard。';
 points=data.points||[];const p=points.at(-1)||{};
 $('sub').textContent=sub+(p.i?' · 第 '+p.i+' 轮':'')+(p.episodes?' · 累计 '+p.episodes+' 局':'');
 $('progress').hidden=!live;
 $('progress').firstElementChild.style.width=(Math.min(1,points.length/(data.data?.iterations||1))*100)+'%';
 const r=data.report?.rows?.[0];
 $('stats').innerHTML=[['平均奖励',p.reward?.toFixed(2)??'—'],['每秒步数',p.speed?.toFixed(0)??'—'],
 [r?'评估触球率':'训练触球率',percent(r?r.touch/r.n:p.touch)],[r?'评估完成率':'训练跌倒率',percent(r?r.survived/r.n:p.fall)]].map(([k,v])=>`<div class="stat"><span>${k}</span><b>${v}</b></div>`).join('');
 plot();
}
async function inspect(r,scroll=true){
 if(!r)return;
 viewing=r.id;
 const detail=await (await fetch('/run/'+r.id)).json();
 if(viewing!==r.id)return;
 monitor(r.name,date(r.id)+' · '+(drillName[r.config.drill]||'定向运球'),'历史记录',detail);
 if(r.nums.length)$('model').value=r.id+':'+r.nums.at(-1);
 $('drill').value=r.config.drill||'dribble';hint();
 renderReport(detail.report);
 if(scroll)$('monitor').scrollIntoView({behavior:'smooth'});
}
function load(r){
 for(const [k,v] of Object.entries(r.config))if(field(k))field(k).value=v;
 if(r.config.rewardVersion!==2){
  for(const key of ['ball_tracking','ball_control']){
   field(key).value=defs.find(def=>def[0]===key)[2];
  }
 }
 field('name').value=(r.name+' · 续训').slice(0,36);$('parent').value=r.id+':'+r.nums.at(-1);
 $('drill').value=r.config.drill||'dribble';hint();form.scrollIntoView({behavior:'smooth'});
}
async function update(){
 if(polling)return;polling=true;
 try{
  const s=await (await fetch('/state')).json();current=s.job;runs=s.runs;
  busy=['running','paused','stopping'].includes(current?.status);
  $('online').textContent=busy?'CPU · '+current.phase:'CPU · 本机就绪';
  const sig=JSON.stringify(runs);
  if(signature!==sig){signature=sig;opts()}
  $('controls').hidden=!busy;$('latest').hidden=!current;
  $('pause').textContent=current?.status==='paused'?'继续':'暂停';
  for(const id of ['start','evaluate','compareBtn','preview','export'])$(id).disabled=busy||(id!=='start'&&!$('model').value);
  reportList=s.reports;
  $('reports').innerHTML=reportList.map((r,i)=>`<div class="line run"><span>${esc(desc(r.key))} · ${drillName[r.drill]} · ${r.rows[0].n} 局</span><span class="spacer"></span><button data-report="${i}">${r.video?'播放':'查看'}</button></div>`).join('')||'<p>这里会保存手动评估与并排回放。</p>';
  if(initial&&!current)await inspect(runs.find(r=>r.id===$('model').value.split(':')[0]),false);
  initial=false;
  if(!current)return;
  const j=current,tag=j.id+j.status;
  if(j.kind==='train'&&!viewing)monitor(j.data.name,drillName[j.data.drill]+' · 新增 '+j.data.iterations+' 轮',j.status==='paused'?'已暂停':j.phase,{...j,report:j.result},busy);
  if(j.kind!=='train'&&busy&&!viewing)$('phase').textContent=j.status==='paused'?'已暂停':j.phase;
  if(lastJob!==tag){
   lastJob=tag;
   if(j.status==='error'){note(j.phase+'  '+j.tail.slice(-350));$('log').textContent=j.tail}
   if(j.status==='stopped')note('已停止。已保存的检查点可在实验记录中继续训练。');
   if(!busy&&j.kind!=='train')$('phase').textContent=j.phase;
   if(j.status==='done'){
    if(j.result.rows){$('model').value=j.result.key;renderReport(j.result)}
    if(j.kind==='export'){
     $('download').href='/download/'+j.result.key;$('download').hidden=false;
     $('download').textContent='下载 '+desc(j.result.key)+' · ONNX';$('download').click();
    }
   }
  }
 }catch(e){$('online').textContent='连接中断';note('请检查本地服务，重新连接后刷新页面。'+e.message)}
 finally{polling=false}
}
async function post(kind){
 note();const data=Object.fromEntries(new FormData(form));
 for(const [k] of defs)data[k]=+data[k];
 for(const k of ["seed","evalCount","trainSeconds","evalSeconds"])data[k]=+data[k];
 if(kind!=='train'){data.key=$('model').value;data.other=$('other').value}
 data.id=current?.id;
 try{
  const result=await (await fetch('/'+kind,{method:'POST',headers:{'X-Teacher':token,'Content-Type':'application/json'},body:JSON.stringify(data)})).json();
  if(result.error)return note(result.error);
  viewing=false;$('download').hidden=true;
  if(kind==='train'){$('monitor').scrollIntoView({behavior:'smooth'});renderReport(null)}
  await update();
 }catch(e){note('操作失败，请刷新。'+e.message)}
}
$('runs').onclick=e=>{const d=e.target.dataset;if(d.view!=null)inspect(runs[d.view]);if(d.load!=null)load(runs[d.load])};
$('reports').onclick=e=>{const i=e.target.dataset.report;if(i!=null)renderReport(reportList[i])};
$('metric').onchange=plot;new ResizeObserver(plot).observe($('plot'));
$('drill').onchange=$('parent').onchange=hint;
$('latest').onclick=()=>{viewing=false;lastJob='';update()};
$('defaults').onclick=()=>{form.reset();hint()};
$('new').onclick=()=>{form.reset();$('parent').value='';field('name').select();hint()};
form.onsubmit=e=>{e.preventDefault();post('train')};
$('pause').onclick=()=>post(current.status==='paused'?'continue':'pause');
$('stop').onclick=()=>$('confirm').showModal();$('yes').onclick=()=>post('stop');
$('refresh').onclick=update;
for(const [id,k] of Object.entries({compareBtn:'compare',evaluate:'evaluate',preview:'preview',export:'export'}))$(id).onclick=()=>post(k);
update();setInterval(update,2000);
