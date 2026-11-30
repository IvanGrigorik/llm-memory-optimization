'use strict';
// Kernel evaluations: a speedup bar chart with one bar per round (round 0 is
// the original kernel). "Evaluations" shows one selected kernel's code and data below the
// chart; "Compare" diffs two selected kernels and shows their results side by side.
// Uses helpers and state defined in app.js ($, esc, badge, fold, panel, file, speed, state).

const evalState = {tab:'evaluations', selected:null, comparison:[], runId:null};

function msText(value) {return typeof value==='number'&&Number.isFinite(value)?`${value.toFixed(3)} ms`:'—';}

// One item per round, with the speedup measured directly against round 0.
// The speedup with the kernel's slowest and its fastest timed run, each against the median baseline time.
// With several timed cases the two ends are geometric means over the cases, like the speedup itself.
function speedupRange(perf) {
  const cases=perf.cases?Object.values(perf.cases):[perf];
  let low=0,high=0;
  for(const item of cases){
    if(!(item.baseline_ms>0&&item.min_ms>0&&item.max_ms>0))return null;
    low+=Math.log(item.baseline_ms/item.max_ms);high+=Math.log(item.baseline_ms/item.min_ms);
  }
  return cases.length?[Math.exp(low/cases.length),Math.exp(high/cases.length)]:null;
}

// Speedup of a round over the expert reference kernel: reference time / round time, a geometric mean over
// the timed cases. The two ends use the round's slowest and fastest timed run. Null without a reference.
function referenceSpeedup(perf, reference) {
  const cases=perf.cases||(perf.case?{[perf.case]:perf}:{}),names=Object.keys(cases);
  let mid=0,low=0,high=0,ranged=true;
  for(const name of names){
    const expert=reference.cases[name],item=cases[name];
    if(!(expert&&expert.ms>0&&item.ms>0))return null;
    mid+=Math.log(expert.ms/item.ms);
    if(item.min_ms>0&&item.max_ms>0){low+=Math.log(expert.ms/item.max_ms);high+=Math.log(expert.ms/item.min_ms);}else ranged=false;
  }
  if(!names.length)return null;
  return {total:Math.exp(mid/names.length),range:ranged?[Math.exp(low/names.length),Math.exp(high/names.length)]:null};
}

function kernelEvaluations(run=state.run) {
  return [...run.rounds].sort((a,b)=>a.number-b.number).map(round=>{
    const results=round.results||{},perf=results.performance||{};
    const kind=round.number===0?'baseline':round.in_progress?'running':round.number===run.best?'accepted':results.correct?'rejected':'failed';
    return {id:`round-${round.number}`,short:`R${round.number}`,title:`Round ${round.number} · ${round.name.replace(/^round_\d+_/,'')}`,
      root:round.path+'/',total:typeof perf.speedup_vs_baseline==='number'?perf.speedup_vs_baseline:null,ms:perf.ms,
      range:typeof perf.speedup_vs_baseline==='number'?speedupRange(perf):null,
      expert:run.reference&&results.correct?referenceSpeedup(perf,run.reference):null,
      status:{baseline:'Original kernel',accepted:'Best so far',rejected:'Correct',failed:'Failed checks',running:'In progress'}[kind],kind,round,results};
  });
}

function editableFiles(item, run=state.run) {
  const wanted=(run.spec?.editable_paths||[]).map(p=>item.root+'kernel/'+p);
  return wanted.filter(p=>run.files.some(f=>f.path===p));
}

function evaluationChart(items, context, expert=null) {
  const comparing=context==='compare';
  if(expert)items=items.map(item=>({...item,total:item.expert?item.expert.total:null,range:item.expert?item.expert.range:null}));
  const against=expert?esc(expert):'baseline';
  const width=Math.max(900,items.length*60+100),height=360,left=66,right=24,top=34,bottom=58;
  const plotWidth=width-left-right,plotHeight=height-top-bottom,band=plotWidth/items.length;
  const maximum=Math.max(1,...items.map(item=>Math.max(item.total||0,item.range?item.range[1]:0)))*1.15;
  const rough=maximum/5,power=10**Math.floor(Math.log10(rough));
  const step=([1,2,2.5,5,10].find(value=>value>=rough/power)||10)*power;
  const ceiling=Math.ceil(maximum/step)*step;
  const y=value=>top+plotHeight*(1-value/ceiling);
  const ticks=Array.from({length:Math.round(ceiling/step)+1},(_,index)=>index*step);
  const tick=value=>Number(value.toFixed(2)).toString();
  return `<div class="speedup-chart-scroll"><svg class="speedup-chart" viewBox="0 0 ${width} ${height}" role="group" aria-label="Speedup over ${against} for every kernel">
    ${ticks.map(value=>`<line class="chart-grid" x1="${left}" y1="${y(value)}" x2="${width-right}" y2="${y(value)}"/><text class="chart-tick" x="${left-10}" y="${y(value)+4}" text-anchor="end">${tick(value)}×</text>`).join('')}
    <line class="chart-baseline" x1="${left}" y1="${y(1)}" x2="${width-right}" y2="${y(1)}"/>
    <line class="chart-axis" x1="${left}" y1="${top}" x2="${left}" y2="${top+plotHeight}"/>
    <line class="chart-axis" x1="${left}" y1="${top+plotHeight}" x2="${width-right}" y2="${top+plotHeight}"/>
    <text class="chart-axis-label" transform="translate(17 ${top+plotHeight/2}) rotate(-90)" text-anchor="middle">Speedup over ${against}</text>
    <text class="chart-axis-label" x="${left+plotWidth/2}" y="${height-9}" text-anchor="middle">Round</text>
    ${items.map((item,index)=>{
      const value=item.total,x=left+band*(index+.5),barWidth=Math.min(44,band*.62);
      const slot=comparing?evalState.comparison.indexOf(item.id):-1;
      const selected=comparing?slot>=0:item.id===evalState.selected;
      const range=value==null?null:item.range,cap=Math.min(7,barWidth/4);
      const description=`${item.title}: ${value==null?'no speedup measurement':speed(value)+' over '+(expert||'baseline')+(range?` (slowest to fastest timed run: ${speed(range[0])} to ${speed(range[1])})`:'')}, ${item.status}`;
      return `<g class="evaluation-bar ${item.kind} ${selected?'selected':''}" data-eval-bar="${esc(item.id)}" data-chart-context="${context}" ${comparing?`data-comparison-slot="${slot<0?'':'AB'[slot]}"`:''} role="button" tabindex="0" aria-label="${esc(description)}" aria-pressed="${selected}">
        <title>${esc(description)}${item.ms==null?'':` · ${msText(item.ms)}`}</title>
        <rect class="chart-hit" x="${left+band*index+2}" y="${top-22}" width="${band-4}" height="${plotHeight+47}" rx="6"/>
        ${comparing?`<text class="chart-slot" x="${x}" y="${top-8}" text-anchor="middle">${slot<0?'':'AB'[slot]}</text>`:''}
        ${value==null?`<path class="chart-no-measurement ${item.kind}" d="M ${x-7} ${y(0)-15} l 14 14 M ${x+7} ${y(0)-15} l -14 14"/><text class="chart-bar-label" x="${x}" y="${y(0)-23}" text-anchor="middle">${item.kind==='failed'?'Failed':item.kind==='running'?'Running':'—'}</text>`
          :`<rect class="chart-bar" x="${x-barWidth/2}" y="${y(value)}" width="${barWidth}" height="${plotHeight*value/ceiling}" rx="4"/>${range?`<path class="chart-range" d="M ${x} ${y(range[0])} V ${y(range[1])} M ${x-cap} ${y(range[0])} h ${2*cap} M ${x-cap} ${y(range[1])} h ${2*cap}"/>`:''}<text class="chart-bar-label" x="${x}" y="${y(range?Math.max(value,range[1]):value)-10}" text-anchor="middle">${speed(value)}</text>`}
        <text class="chart-iteration" x="${x}" y="${y(0)+23}" text-anchor="middle">${esc(item.short)}</text>
      </g>`;
    }).join('')}
  </svg></div>`;
}

function evaluationSummary(item) {
  const r=item.results||{},c=r.correctness||{};
  const chips=[badge(item.status,item.kind==='accepted'?'good':item.kind==='failed'?'bad':''),
    badge(`vs baseline: ${item.total==null?'—':speed(item.total)}`),badge(`Median: ${msText(item.ms)}`)];
  if(r.base_round!=null)chips.push(badge(`Built on round ${r.base_round}`));
  if(item.round.number){
    const failed=(item.round.attempts||[]).filter(a=>a.checked&&!a.correct).length;
    chips.push(badge(`Attempts: ${(item.round.attempts||[]).length||r.attempts||'—'}${failed?` (${failed} failed)`:''}`,failed?'bad':''));
  }
  for(const key of ['build','cases','heldout','sanitizer'])if(c[key])chips.push(badge(`${key}: ${c[key]}`,c[key]==='passed'?'good':c[key]==='failed'?'bad':''));
  let html=`<div class="meta">${chips.join('')}</div>`;
  if((r.strategies||[]).length)html+=`<p class="eval-transformation"><strong>Strategies:</strong> ${esc(r.strategies.join(', '))}</p>`;
  if(c.error)html+=`<p class="error">${esc(c.error)}</p>`;
  return html;
}

function evaluationData(item) {
  const run=state.run,paths=[];
  for(const name of ['summary.md','results.json'])
    if(run.files.some(f=>f.path===item.root+name))paths.push(item.root+name);
  const profile=run.files.some(f=>f.path===item.root+'profile/summary.json')?fold('Profile · what Finder reads',`<div data-profile="${esc(item.root+'profile/summary.json')}" data-round="${item.round.number}"></div>`):'';
  return paths.map(path=>fold(esc(path.slice(item.root.length)),`<div data-file="${esc(path)}" data-binary="false"></div>`)).join('')+profile;
}

async function codePanels(item, node) {
  const id=state.id,paths=editableFiles(item);
  if(!paths.length){node.innerHTML='<p class="muted">This round produced no kernel code.</p>';return;}
  const parts=await Promise.all(paths.map(async path=>{try{return panel(path,await file(path,id));}catch(e){return `<p class="error">${esc(path)}: ${esc(e.message)}</p>`;}}));
  if(state.id===id&&node.isConnected)node.innerHTML=parts.join('');
}

function selectKernelEvaluation(id, scroll=false) {
  const item=kernelEvaluations().find(entry=>entry.id===id),container=$('eval-selection');
  if(!item||!container)return;
  evalState.selected=id;
  document.querySelectorAll('[data-chart-context="evaluations"]').forEach(bar=>{
    const selected=bar.dataset.evalBar===id;bar.classList.toggle('selected',selected);bar.setAttribute('aria-pressed',selected);
  });
  const jump=`<button data-jump="round-${item.round.number}">Open round ${item.round.number} in the timeline ↓</button>`;
  container.innerHTML=`<div class="eval-heading"><h3>${esc(item.title)}</h3>${jump}</div>${evaluationSummary(item)}<details class="card" open><summary><strong class="summary-text">Kernel code<small>Exact saved source</small></strong></summary><div class="body" data-eval-code>Loading saved source…</div></details>${fold('Evaluation data · timings, checks and metadata',evaluationData(item)||'<p class="muted">No evaluation data saved.</p>')}`;
  codePanels(item,container.querySelector('[data-eval-code]'));
  if(scroll)container.scrollIntoView({block:'start',behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth'});
}

function lineDiff(a,b) {
  const left=a.split('\n'),right=b.split('\n');
  let lines=[];
  if(left.length*right.length>2500000)lines=[...left.map(t=>['-',t]),...right.map(t=>['+',t])];
  else {
    const matrix=Array.from({length:left.length+1},()=>new Uint32Array(right.length+1));
    for(let i=left.length-1;i>=0;i--)for(let j=right.length-1;j>=0;j--)matrix[i][j]=left[i]===right[j]?matrix[i+1][j+1]+1:Math.max(matrix[i+1][j],matrix[i][j+1]);
    let i=0,j=0;
    while(i<left.length||j<right.length){
      if(i<left.length&&j<right.length&&left[i]===right[j]){lines.push([' ',left[i++]]);j++;}
      else if(j<right.length&&(i===left.length||matrix[i][j+1]>=matrix[i+1][j]))lines.push(['+',right[j++]]);
      else lines.push(['-',left[i++]]);
    }
  }
  const changed=lines.filter(([k])=>k!==' ').length;
  return `<p class="muted">${changed?`${lines.filter(([k])=>k==='-').length} lines removed, ${lines.filter(([k])=>k==='+').length} lines added`:'No differences'}</p><pre class="code diff" tabindex="0">${lines.map(([kind,t])=>`<span class="diff-line ${kind==='+'?'diff-add':kind==='-'?'diff-remove':'diff-plain'}">${kind} ${esc(t)}</span>`).join('')}</pre>`;
}

async function diffPanels(a,b,node) {
  const id=state.id,names=[...new Set([...editableFiles(a),...editableFiles(b)].map(p=>p.split('/kernel/').pop()))];
  const read=async (item,name)=>{try{return await file(item.root+'kernel/'+name,id);}catch{return '';}};
  const parts=await Promise.all(names.map(async name=>`<h4 class="diff-file">${esc(name)}</h4>${lineDiff(await read(a,name),await read(b,name))}`));
  if(state.id===id&&node.isConnected)node.innerHTML=parts.join('')||'<p class="muted">No kernel source saved.</p>';
}

function updateKernelComparison() {
  const container=$('eval-comparison');if(!container)return;
  const all=kernelEvaluations(),selected=evalState.comparison.map(id=>all.find(item=>item.id===id)).filter(Boolean);
  document.querySelectorAll('[data-chart-context="compare"]').forEach(bar=>{
    const slot=evalState.comparison.indexOf(bar.dataset.evalBar),name=slot<0?'':'AB'[slot];
    bar.classList.toggle('selected',slot>=0);bar.dataset.comparisonSlot=name;bar.setAttribute('aria-pressed',slot>=0);
    const label=bar.querySelector('.chart-slot');if(label)label.textContent=name;
  });
  $('comparison-selections').innerHTML=['A','B'].map((name,index)=>`<span class="comparison-choice choice-${name.toLowerCase()}"><strong>${name}</strong> ${selected[index]?`${esc(selected[index].title)} · ${selected[index].total==null?'—':speed(selected[index].total)}`:'Select a bar'}</span>`).join('');
  $('compare-swap').disabled=selected.length<2;$('compare-clear').disabled=!selected.length;
  if(selected.length<2){container.innerHTML=`<div class="empty">Select ${selected.length?'one more bar':'two bars'} above to see the kernel diff and both results side by side.</div>`;return;}
  const [a,b]=selected,ratio=a.ms>0&&b.ms>0?a.ms/b.ms:a.total&&b.total?b.total/a.total:null;
  const column=(item,name)=>`<article class="comparison-result"><h3>${name} · ${esc(item.title)}</h3>${evaluationSummary(item)}${fold('Kernel code',`<div data-eval-code-for="${esc(item.id)}">Loading…</div>`)}${fold('Evaluation data',evaluationData(item)||'<p class="muted">No evaluation data saved.</p>')}</article>`;
  container.innerHTML=`<details class="card" open><summary><strong class="summary-text">Kernel diff · A → B<small>− removed from A · + added in B</small></strong></summary><div class="body" data-eval-diff>Loading saved sources…</div></details><div class="compare-timing"><div><strong>${a.total==null?'—':speed(a.total)}</strong><span>A · vs baseline · ${msText(a.ms)}</span></div><div><strong>${b.total==null?'—':speed(b.total)}</strong><span>B · vs baseline · ${msText(b.ms)}</span></div><div><strong>${ratio==null?'—':speed(ratio)}</strong><span>B speedup over A</span></div></div><div class="comparison-results">${column(a,'A')}${column(b,'B')}</div>`;
  diffPanels(a,b,container.querySelector('[data-eval-diff]'));
  for(const item of [a,b])codePanels(item,container.querySelector(`[data-eval-code-for="${CSS.escape(item.id)}"]`));
}

function selectKernelComparison(id) {
  const index=evalState.comparison.indexOf(id);
  if(index>=0)evalState.comparison.splice(index,1);
  else if(evalState.comparison.length<2)evalState.comparison.push(id);
  else evalState.comparison[1]=id;
  updateKernelComparison();
}

// A second chart, only for benchmarks with an expert reference kernel: the same bars, measured against it.
function expertChart(items) {
  const reference=state.run.reference;
  if(!reference||!items.some(item=>item.expert))return '';
  const name=reference.name||'expert kernel';
  return `<h3 class="chart-title">Speedup over ${esc(name)}</h3>${evaluationChart(items,'evaluations',name)}<p class="hint">Bars show ${esc(name)}\u2019s time divided by the round\u2019s median time, so above the dashed 1× line the round is faster than ${esc(name)}. The line on each bar uses the round\u2019s slowest and fastest timed run. ${esc(reference.note||'')}</p>`;
}

function renderKernelEvaluations() {
  const node=$('evaluations');if(!node)return;
  if(evalState.runId!==state.id){evalState.runId=state.id;evalState.selected=null;evalState.comparison=[];}
  const items=kernelEvaluations();
  if(evalState.selected&&!items.some(item=>item.id===evalState.selected))evalState.selected=null;
  evalState.comparison=evalState.comparison.filter(id=>items.some(item=>item.id===id));
  const tabs=`<div class="eval-tabs" role="tablist">${[['evaluations','Evaluations'],['compare','Compare']].map(([key,label])=>`<button role="tab" data-eval-tab="${key}" aria-selected="${evalState.tab===key}" class="${evalState.tab===key?'active':''}">${label}</button>`).join('')}</div>`;
  const legend=`<div class="chart-legend"><span><i class="legend-bar accepted" aria-hidden="true"></i> Best so far</span><span><i class="legend-bar rejected" aria-hidden="true"></i> Correct</span><span><i class="legend-failure" aria-hidden="true">×</i> Failed checks</span><span><i class="legend-range" aria-hidden="true"></i> Slowest to fastest timed run</span><span><i class="legend-baseline" aria-hidden="true"></i> Round 0 · 1×</span></div>`;
  let body;
  if(items.length<2&&evalState.tab==='compare')body='<div class="empty">Compare becomes available once a round finishes.</div>';
  else if(evalState.tab==='evaluations')
    body=`${legend}${evaluationChart(items,'evaluations')}${expertChart(items)}<p class="hint">Select a bar to see that round’s kernel code, summary and results below. Bars show the speedup over round 0, from median times; the line on each bar spans the speedup with the kernel\u2019s slowest and fastest timed run. Use Tab, then Enter, to select with the keyboard.</p><section id="eval-selection" aria-live="polite">${'<div class="empty">Select a bar above to see its kernel code, checks and timings.</div>'}</section>`;
  else
    body=`${legend}${evaluationChart(items,'compare')}<p class="hint">Select two bars: first A, then B. A third bar replaces B. Click a selected bar to deselect it.</p><div class="comparison-toolbar"><div id="comparison-selections" class="comparison-selections"></div><div class="comparison-actions"><button type="button" id="compare-swap">Swap A / B</button><button type="button" id="compare-clear">Clear selection</button></div></div><section id="eval-comparison" aria-live="polite"></section>`;
  node.innerHTML=`<div class="toolbar eval-toolbar"><h2>Kernel evaluations</h2>${tabs}</div><div class="eval-panel">${body}</div>`;
  if(evalState.tab==='evaluations'&&evalState.selected)selectKernelEvaluation(evalState.selected);
  if(evalState.tab==='compare'&&$('eval-comparison')){
    $('compare-swap').onclick=()=>{evalState.comparison.reverse();updateKernelComparison();};
    $('compare-clear').onclick=()=>{evalState.comparison=[];updateKernelComparison();};
    updateKernelComparison();
  }
}

function activateEvaluationBar(bar) {
  if(bar.dataset.chartContext==='compare')selectKernelComparison(bar.dataset.evalBar);
  else selectKernelEvaluation(bar.dataset.evalBar,true);
}

document.addEventListener('click',event=>{
  const tab=event.target.closest('[data-eval-tab]');
  if(tab){evalState.tab=tab.dataset.evalTab;renderKernelEvaluations();return;}
  const bar=event.target.closest('[data-eval-bar]');
  if(bar)activateEvaluationBar(bar);
});
document.addEventListener('keydown',event=>{
  const bar=event.target.closest?.('[data-eval-bar]');
  if(!bar)return;
  if(event.key==='Enter'||event.key===' '){event.preventDefault();activateEvaluationBar(bar);}
  if(event.key==='ArrowRight'||event.key==='ArrowLeft'){
    const bars=[...bar.parentNode.querySelectorAll('[data-eval-bar]')],next=bars[bars.indexOf(bar)+(event.key==='ArrowRight'?1:-1)];
    if(next){event.preventDefault();next.focus();}
  }
});
