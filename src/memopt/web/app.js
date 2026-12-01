'use strict';
const $ = id => document.getElementById(id);
const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const text = v => typeof v === 'string' ? v : JSON.stringify(v ?? null, null, 2);
const state = {runs:[], run:null, id:null, request:0, files:new Map(), details:new Map(), detailIndex:0};
const badge = (v, cls='') => `<span class="badge ${cls}">${esc(v)}</span>`;
const fold = (title, body, attrs='') => `<details class="card" ${attrs}><summary><strong class="summary-text">${title}</strong></summary><div class="body">${body}</div></details>`;
const panel = (title, value) => `<div class="panel"><div class="panel-head"><h3>${esc(title)}</h3><button data-fullscreen>Fullscreen</button></div><pre tabindex="0">${esc(text(value))}</pre></div>`;
const num = v => v == null ? 'Unknown' : Number(v).toLocaleString();
const speed = v => typeof v === 'number' && Number.isFinite(v) ? `${v.toFixed(2)}×` : '—';
async function get(url) {const r=await fetch(url); if(!r.ok) throw Error(`Could not load saved data (${r.status}). Refresh to try again.`); return r;}
function fileURL(path, id=state.id) {return `/api/file?${new URLSearchParams({id,path})}`;}
async function file(path, id=state.id) {
  const key=id+'/'+path;
  if(!state.files.has(key)) state.files.set(key, get(fileURL(path,id)).then(r=>r.text()).catch(e=>{state.files.delete(key);throw e;}));
  return state.files.get(key);
}
function files(prefix, run=state.run) {return run.files.filter(f=>f.path.startsWith(prefix)).map(f=>fold(esc(f.path.slice(prefix.length)||f.path), `<p class="muted">${num(f.size)} bytes · <a href="${esc(fileURL(f.path))}" download="${esc(f.path.split('/').pop())}">Download</a></p><div data-file="${esc(f.path)}" data-binary="${f.binary}"></div>`)).join('') || '<p class="muted">No saved artifacts at this stage.</p>';}
function listRuns() {
  const q=$('run-search').value.toLowerCase();
  $('count').textContent=state.runs.length;
  $('runs').innerHTML=state.runs.filter(r=>`${r.id} ${r.benchmark} ${r.model}`.toLowerCase().includes(q)).map(r=>`<button class="run ${r.id===state.id?'active':''}" data-run="${esc(r.id)}" ${r.id===state.id?'aria-current="true"':''}><strong>${esc(r.benchmark)}</strong><small>${esc(r.status)} · ${r.rounds} rounds · ${speed(r.speedup)}</small><small class="run-id">${esc(r.id)}</small></button>`).join('') || '<p>No matching runs.</p>';
}
async function refresh() {
  try {state.files.clear();state.runs=(await (await get('/api/runs')).json()).runs;listRuns(); const id=state.runs.some(r=>r.id===state.id)?state.id:state.runs[0]?.id;if(id) await select(id);else {$('overview').innerHTML='<p class="empty">No saved runs found in this directory.</p>'; $('timeline').innerHTML=$('journey').innerHTML=$('artifacts').innerHTML='';}}
  catch(e){$('notice').textContent=e.message;}
}
async function select(id) {
  const request=++state.request;state.id=id;listRuns();$('notice').textContent='Loading run…';
  try {const run=await (await get(`/api/run?${new URLSearchParams({id})}`)).json();if(request!==state.request)return;state.run=run;history.replaceState(null,'','#'+encodeURIComponent(id));$('notice').textContent='';$('filter').value='';render();}
  catch(e){if(request===state.request)$('notice').textContent=e.message;}
}
function roundStatus(round) {
  const r=round.results||{};
  if(round.in_progress||!Object.keys(r).length)return 'In progress';
  return round.number===0?'Baseline':r.correct?'Correct':'Failed';
}
function roundSpeed(round) {return round.results?.performance?.speedup_vs_baseline;}
function render() {
  state.details.clear();
  const r=state.run,s=r.summary,u=s.usage||{};
  const current=s.layout==='rounds';
  $('overview').innerHTML=`<p class="eyebrow">SAVED RUN / ${s.method==='single_agent'?'SINGLE AGENT':s.method==='cudaforge'?'CUDAFORGE-STYLE · JUDGE → CODER':'FINDER → FIXER'}${s.rlm?' · RLM':''}</p><h1>${esc(s.benchmark)}</h1><div class="run-path">${esc(s.id)}</div><div class="meta">${badge(s.status)}${badge(s.mode)}${badge(s.model)}${badge('Effort: '+(s.reasoning_effort||'not recorded'))}</div><div class="stats">${[['Best vs baseline',speed(s.speedup)],['Best round',s.best||'—'],['Rounds',`${s.completed_rounds}/${s.target_rounds||'—'}`],['Correct rounds',current?`${s.correct} / ${s.rounds}`:'—'],['Model cost',u.cost_usd==null?'Unknown':`$${u.cost_usd.toFixed(4)}`],['Reasoning tokens',num(u.reasoning_tokens)]].map(([k,v])=>`<div class="stat"><strong>${esc(v)}</strong><span>${k}</span></div>`).join('')}</div>${s.reason?`<p class="muted">${esc(s.reason)}</p>`:''}`;
  if(!current){
    $('journey').innerHTML='';$('evaluations').innerHTML='';
    $('timeline').innerHTML=`<p class="empty">This run uses an older folder layout. Its saved files are listed below.</p>`+fold('Run context · configuration, hardware and usage',panel('Configuration',r.config)+panel('Benchmark contract',r.spec)+panel('Hardware',r.hardware)+panel('Usage',u))+(s.layout==='probe'?fold('Saved model responses','<div data-probe></div>'):'');
  } else {
    $('journey').innerHTML=`<section class="journey"><h2>Optimization journey</h2><p class="muted">Every speedup is measured directly against round 0, the original kernel. Select a round to inspect it.</p><div class="round-links">${r.rounds.map(round=>`<button class="round-link" data-jump="round-${round.number}"><span>Round ${round.number}${round.number===r.best?' · best':''}</span><strong>${speed(roundSpeed(round))}</strong><small>${esc(roundStatus(round))}${round.results?.base_round!=null?` · built on ${round.results.base_round}`:''}</small></button>`).join('')}</div></section>`;
    $('timeline').innerHTML=r.rounds.map(roundView).join('')+(r.rounds.length<2?'<p class="empty">No optimization rounds saved yet.</p>':'')+fold('Best saved · source and diff',files('best/'),'id="final"')+fold('Run context · configuration, hardware and usage',panel('Configuration',r.config)+panel('Benchmark contract',r.spec)+panel('Hardware',r.hardware)+panel('Usage',u));
    if(typeof renderKernelEvaluations==='function')renderKernelEvaluations();
  }
  $('artifacts').innerHTML=fold('All saved artifacts', '<label for="artifact-filter">Filter file paths</label><input id="artifact-filter" class="artifact-search" type="search" placeholder="Source, logs, profiles…"><div class="file-list" id="file-list">'+files('')+'</div>')+(r.files.some(f=>f.path==='learned_strategies.md')?fold('Strategies in the fastest kernel · listed by the agent after the last round','<div data-file="learned_strategies.md" data-binary="false"></div>','id="strategies"'):'');
}
// What Finder's read_profile(round) returns; other profiler files stay in "All saved artifacts".
function profileView(r) {
  const summary=r.path+'/profile/summary.json',full=r.path+'/profile/profile.json';
  const has=path=>state.run.files.some(f=>f.path===path);
  let html='';
  if(has(full))html+=fold('Full Nsight Compute profile · profile_kernel('+r.number+')',`<div data-full-profile="${esc(full)}"></div>`);
  if(has(summary))html+=`<div data-profile="${esc(summary)}" data-round="${r.number}"></div>`;
  if(html)return html;
  if(state.run.summary.rlm&&r.results?.correct)return '<p class="muted">Not profiled: Finder did not call profile_kernel for this round.</p>';
  return '<p class="muted">No profile: this round failed its checks or the run is source-only.</p>';
}
// profile.json from profile_kernel: show Nsight Compute's findings and section values; the rest stays in the file.
function fullProfileView(raw,path) {
  const p=JSON.parse(raw),rules=p.rules||[],sections=p.sections||[];
  const lines=(p.source||[]).length,sass=(p.source||[]).reduce((n,l)=>n+(l.sass||[]).length,0);
  const bySection={};for(const s of sections)(bySection[s.section]??=[]).push(`${s.name}: ${s.value??'—'} ${s.unit||''}`.trim());
  return `<div class="meta">${badge(Object.keys(p.metrics||{}).length+' metrics')}${badge(sections.length+' section values')}${badge(rules.length+' rule findings')}${badge(lines+' source lines · '+sass+' SASS instructions')}</div>`+
    panel('Nsight Compute rule findings',rules.map(r=>`[${r.type}] ${r.section} · ${r.rule}${r.estimated_speedup!=null?` (est. speedup ${r.estimated_speedup}${r.estimated_speedup_type?' '+r.estimated_speedup_type:''})`:''}\n${r.description}`).join('\n\n')||'None')+
    panel('Section values',Object.entries(bySection).map(([k,v])=>`## ${k}\n${v.join('\n')}`).join('\n\n')||'None')+
    `<p class="muted">Every metric and the per-line CUDA/SASS counters are in <code>${esc(path)}</code> (Artifacts).</p>`;
}
function agentProfile(raw,round) {
  const p=JSON.parse(raw);
  return {round,case:p.case_id,kernel:p.kernel_name,
    metrics:(p.metrics||[]).map(m=>({name:m.name,value:m.value,unit:m.unit||'',...(m.value==null?{raw_value:m.raw_value}:{})})),
    derived:p.derived||[],launch:p.launch||{},missing:p.missing||[]};
}
function spread(min,max) {return min==null||max==null?'':` (min ${Number(min).toFixed(4)}, max ${Number(max).toFixed(4)})`;}
function roundView(r) {
  const results=r.results||{},perf=results.performance||{},c=results.correctness||{};
  const strategies=(results.strategies||[]).join(' · ')||(r.number===0?'Original kernel':'No selection');
  const checks=['build','cases','heldout','sanitizer'].map(k=>badge(`${k}: ${c[k]||'—'}`,c[k]==='passed'?'good':c[k]==='failed'?'bad':'')).join('');
  const resultsBody=`<div class="meta">${badge(roundStatus(r),results.correct?'good':'bad')}${badge('vs baseline: '+speed(perf.speedup_vs_baseline))}${badge('time: '+(perf.ms==null?'—':Number(perf.ms).toFixed(4)+' ms'+spread(perf.min_ms,perf.max_ms)))}${badge('baseline: '+(perf.baseline_ms==null?'—':Number(perf.baseline_ms).toFixed(4)+' ms'+spread(perf.baseline_min_ms,perf.baseline_max_ms)))}${r.number?badge('attempts: '+(results.attempts??'—')):''}</div><div class="meta">${checks}</div>${c.error?`<p class="error">${esc(c.error)}</p>`:''}${panel('results.json',results)}`;
  const failedAttempts=r.attempts.filter(a=>a.checked&&!a.correct).length;
  return `<details class="card round" id="round-${r.number}" data-search="${esc((r.name+' '+text(results)).toLowerCase())}" ${r.number===state.run.rounds[1]?.number?'open':''}><summary><strong class="summary-text">Round ${r.number}<small>${esc(strategies)}</small></strong>${badge(roundStatus(r),results.correct?'good':Object.keys(results).length?'bad':'')}${badge(speed(perf.speedup_vs_baseline)+' vs baseline')}${results.base_round!=null?badge('built on round '+results.base_round):''}${r.attempts.length?badge(`${r.attempts.length} ${r.attempts.length===1?'attempt':'attempts'}${failedAttempts?` · ${failedAttempts} failed`:''}`,failedAttempts?'bad':''):''}</summary><div class="body">${r.in_progress?'<p class="muted">This round is still running. Its kernel, profile, summary and results appear when it finishes.</p>':`<p class="run-path">${esc(r.path)}</p>${fold('Kernel',files(r.path+'/kernel/'))}${fold(state.run.summary.method==='single_agent'?'Profile · returned to the agent':state.run.summary.method==='cudaforge'?'Profile · saved for inspection (the Judge sees only the fixed metric list in its prompt)':'Profile · what Finder reads',profileView(r))}${fold('Summary',`<div data-file="${esc(r.path+'/summary.md')}" data-binary="false"></div>`)}${fold('Results · correctness & performance',resultsBody)}`}${r.number===0?'':`<div class="conversation" data-round-transcript="${r.number}"></div>`}</div></details>`;
}
// A final answer is a JSON value, sometimes inside a code fence or after a short preface.
function jsonAnswer(content) {
  if(typeof content!=='string')return null;
  const t=content.trim(),fence=t.match(/```[A-Za-z]*[ \t]*\n?([\s\S]*?)```/),start=t.search(/[\[{]/);
  for(const candidate of [t,fence?.[1]?.trim(),start>0?t.slice(start):null]){
    if(!candidate)continue;
    try{const value=JSON.parse(candidate);if(value&&typeof value==='object')return value;}catch{}
  }
  return null;
}
// One panel per field: strings (a kernel, a summary) keep their real newlines.
function answerPanels(title,value) {
  if(!value||typeof value!=='object'||Array.isArray(value))return panel(title,value);
  return `<div class="answer-fields">${Object.entries(value).map(([key,field])=>panel(`${title} · ${key}`,field)).join('')}</div>`;
}
function responseBody(content) {
  const answer=jsonAnswer(content);
  if(!answer)return panel('Assistant response',content);
  return answerPanels('JSON answer',answer)+lazyInspection('Raw assistant response',content);
}
function lazyInspection(title,value,fields=false) {
  const key=String(++state.detailIndex);
  state.details.set(key,{title,value,fields});
  return fold(esc(title),`<div data-inspection="${key}"></div>`);
}
function promptContent(value) {
  if(typeof value==='string')return value;
  if(Array.isArray(value))return value.map(part=>typeof part==='string'?part:typeof part?.text==='string'?part.text:text(part)).join('\n\n');
  return value==null?'':text(value);
}
function promptCard(role,type,messages,schemas,fallback='') {
  const title=type==='system'?'System prompt':'Input prompt';
  const value=messages.map(message=>promptContent(message.content)).join('\n\n')||fallback||`No ${title.toLowerCase()} saved in this trace.`;
  let body=`<div class="prompt-panel">${panel(title,value)}</div>`;
  if(type==='system'&&schemas)body+=lazyInspection('Native tool schemas',schemas);
  return transcriptCard({role,kind:'prompt',prompt_type:type},body,title);
}
function parsed(value) {try{return typeof value==='string'?JSON.parse(value):value;}catch{return value;}}
function eventTime(value) {
  return Number.isFinite(value)?new Date(value*1000).toLocaleTimeString([], {hour12:false}):'';
}
function transcriptCard(event,body,title,subtitle='') {
  const role=event.label||(event.role==='single_agent'?'Agent':event.role[0].toUpperCase()+event.role.slice(1));
  return `<article class="trace-event" data-transcript-event data-kind="${event.kind}" ${event.prompt_type?`data-prompt="${event.prompt_type}"`: ''} data-role="${esc(event.role)}" data-step="${event.step??''}"><div class="event-time">${esc(eventTime(event.time))}${event.step!=null?`<span>Turn ${esc(event.step)}</span>`:''}</div><details class="card event-card ${event.kind}"><summary>${badge(role,event.role)}<strong class="summary-text">${title}${subtitle?`<small>${esc(subtitle)}</small>`:''}</strong></summary><div class="body">${body}</div></details></article>`;
}
function transcriptEvent(event) {
  if(event.kind==='assistant') {
    const hasReasoning=typeof event.reasoning==='string'&&event.reasoning.length>0;
    const hasContent=event.content!=null&&String(event.content).trim()!=='';
    const usage=event.usage||{};
    const tokens=`<div class="meta">${badge('Input: '+num(usage.input_tokens))}${badge('Output: '+num(usage.output_tokens))}${badge('Reasoning: '+num(event.reasoning_tokens))}</div>`;
    let details='';
    if(event.unmatched)details+='<p class="muted">This saved response has no unambiguous step link. No tool calls are attributed to it.</p>';
    if(event.raw)details+=lazyInspection('Exact request messages & tool schemas',{messages:event.raw.model_input_messages,tools:event.schemas})+lazyInspection('Raw response & timing',{response:event.raw.model_output_message,timing:event.raw.timing,provider:event.event});
    else if(event.event)details+=lazyInspection('Saved response metadata',event.event);
    const preview=value=>String(value).replace(/\s+/g,' ').slice(0,150);
    let html='';
    // Reasoning card first, then the response card; token counts and raw data go with the last card.
    if(hasReasoning)html+=transcriptCard({...event,kind:'reasoning'},panel('Reasoning',event.reasoning)+(hasContent?'':tokens+details),'Reasoning',preview(event.reasoning));
    if(hasContent){
      const answer=jsonAnswer(event.content);
      html+=transcriptCard(event,responseBody(event.content)+tokens+details,answer?'Response · JSON answer':'Response',preview(event.content));
    }
    if(!hasReasoning&&!hasContent)html+=transcriptCard(event,'<p class="muted">In this turn the model wrote no text and no visible reasoning; it only called a tool. The call follows below.</p>'+tokens+details,'Model turn','Only a tool call, no text');
    return html;
  }
  if(event.kind==='tool'&&event.name==='ipython') {
    const args=parsed(event.arguments),code=typeof args?.code==='string'?args.code:text(args);
    let body=panel('Python cell',code);
    body+=event.error?panel('Cell error',event.error):event.has_output?panel('Cell output',event.output):'<p class="muted">No cell output saved.</p>';
    const first=code.split('\n').find(line=>line.trim())||'';
    return transcriptCard(event,body,'Python cell',first.slice(0,150));
  }
  if(event.kind==='feedback'){
    const first=String(event.message||'').split('\n').find(line=>line.trim())||'';
    return transcriptCard(event,panel('Message to the agent',event.message),'Controller / runtime feedback',first.slice(0,150));
  }
  if(event.kind==='tool') {
    const args=parsed(event.arguments);
    let body=`<p class="run-path">Call ID: ${esc(event.call_id||'not recorded')}</p>`+panel('Tool arguments',args);
    body+=event.error?panel('Tool error',event.error):event.has_output?panel('Tool output',event.output):'<p class="muted">No individual tool output saved. Shared historical output, if available, follows these calls.</p>';
    const preview=args&&typeof args==='object'?(args.round!=null?`round ${args.round}`:Array.isArray(args.strategies)?args.strategies.join(', '):''):'';
    return transcriptCard(event,body,`Tool · ${esc(event.name)}`,text(preview).slice(0,150));
  }
  if(event.kind==='repair'){
    const first=String(event.message||'').split('\n').find(line=>line.trim()&&!line.startsWith('#')&&!line.startsWith('Repairs left')&&!line.startsWith('```'))||'';
    return transcriptCard(event,panel('Feedback sent to Fixer',event.message),`Attempt ${event.index} failed · repair request ${event.index}`,first.slice(0,150));
  }
  if(event.kind==='combined')return transcriptCard(event,'<p class="muted">The historical trace saved these tool outputs together. Individual attribution was not retained.</p>'+panel('Combined tool outputs',event.output),'Combined tool outputs','Shared output from the preceding calls');
  if(event.kind==='unlinked_output')return transcriptCard(event,panel('Saved tool result',event),'Saved tool output','No matching tool call saved');
  return transcriptCard(event,panel('Error / validation feedback',event.error),'Error / validation feedback');
}
function agentStatus(trace,available) {
  const labels={success:'Completed',running:'In progress',stopped:'Stopped',failed:'Failed',max_steps_error:'Step limit reached'};
  return labels[trace.state]||(available?'Trace saved':'No saved trace');
}
function handoffSummary(trace) {
  const result=parsed(trace.output)||{};
  const names=Array.isArray(result.strategies)?result.strategies:[];
  const base=result.base_round!=null?`<span class="handoff-strategy">Build on round ${esc(result.base_round)}</span>`:'';
  return base+names.filter(n=>typeof n==='string').map(n=>`<span class="handoff-strategy">${esc(n)}</span>`).join('')||'<p class="muted">No finalized selection saved.</p>';
}
// Method cudaforge: plain model calls without tools, saved per round as [{agent, system, user, reply}].
async function cudaforgeTranscript(node,round,id,request) {
  let calls=[],html='';
  if(round.traces.cudaforge)try{calls=JSON.parse(await file(round.traces.cudaforge,id));}catch(e){html+=`<p class="error">Judge and Coder calls unavailable: ${esc(e.message)}</p>`;}
  if(request!==state.request||!node.isConnected)return;
  const repair=calls.some(c=>c.agent==='judge'&&/correctness auditor/.test(c.system||''));
  const stages=[['judge','finder','Judge',repair?'Name the one critical issue':'Name one bottleneck and one optimisation',repair?'The previous round failed. One model call reads the error and the kernel and returns one issue with a fix hint.':'One model call, no tools. Reads the task, the previous round\'s kernel and CudaForge\'s fixed list of Nsight Compute metrics, and returns exactly one optimisation as JSON.'],
    ['coder','fixer','Coder',repair?'Repair the kernel':'Apply the optimisation','One model call, no tools. Receives the previous round\'s kernel and the Judge\'s reply, and returns the complete new kernel file. One submission per round; a failure is repaired in the next round.']];
  for(const [index,[agent,style,label,action,explanation]] of stages.entries()) {
    const own=calls.filter(c=>c.agent===agent);
    const stageId=`round-${round.number}-${agent}`;
    html+=`<details class="agent-stage ${style}" id="${stageId}" data-agent-role="${style}" open><summary class="stage-header"><span class="stage-number">${index+1}</span><div class="stage-heading"><h3 id="${stageId}-title">${label}<span>${action}</span></h3><p>${explanation}</p></div><span class="stage-status">${own.length?'Call saved':'No saved call'}</span></summary><div class="stage-content"><p class="stage-counts">${own.length} model ${own.length===1?'call':'calls'} <span>·</span> no tools</p><div class="stage-transcript">`;
    for(const call of own) {
      const event={role:style,label};
      if(call.system)html+=transcriptCard({...event,kind:'prompt',prompt_type:'system'},`<div class="prompt-panel">${panel('System prompt',call.system)}</div>`,'System prompt');
      html+=transcriptCard({...event,kind:'prompt',prompt_type:'input'},`<div class="prompt-panel">${panel('Input prompt',call.user)}</div>`,'Input prompt',agent==='judge'?'Task, kernel and metrics':'Kernel and the Judge\'s reply');
      html+=transcriptCard({...event,kind:'assistant'},panel(agent==='judge'?'Judge reply':'Coder reply · new kernel file',call.reply||'(empty reply)'),'Response',String(call.reply||'').replace(/\s+/g,' ').slice(0,150));
    }
    if(!own.length)html+=`<p class="empty">No ${label} call saved yet.</p>`;
    html+='</div></div></details>';
  }
  node.innerHTML=html;
}
async function roundTranscript(node) {
  const id=state.id,run=state.run,request=state.request;
  const round=run.rounds.find(r=>r.number===Number(node.dataset.roundTranscript));
  if(round.traces.cudaforge||run.summary.method==='cudaforge')return cudaforgeTranscript(node,round,id,request);
  const roles=round.traces.single_agent||run.summary.method==='single_agent'?['single_agent']:['finder','fixer'];
  let responses=[],html='';
  try{responses=await events(id,run);}catch(e){html+=`<p class="error">Provider response log unavailable: ${esc(e.message)}</p>`;}
  for(const [index,role] of roles.entries()) {
    const actual=role;
    const single=role==='single_agent';
    const label=single?'Agent':role[0].toUpperCase()+role.slice(1);
    const action=single?'Submit kernels':role==='finder'?'Pick base round & strategies':'Write the kernel & summary';
    const rlm=run.summary.rlm;
    const explanation=single?'One conversation for the whole run. Each submit_kernel call is checked by the controller; this part covers the submissions of this round.':rlm?(role==='finder'?'Runs Python in a sandboxed kernel: reads kernels and summaries, profiles rounds with profile_kernel and explores the JSON in code, then writes answer.json.':'Runs Python in a sandboxed kernel: reads the kernel, writes the new one into answer.json; the controller checks it and sends failures back for repair in the same kernel.'):role==='finder'?'Reads earlier kernels, profiles and summaries, then chooses the round to build on and the strategies.':'Rewrites the chosen kernel; the controller checks each submission and sends failures back for repair.';
    const selected=responses.filter(e=>e.round===round.number&&e.agent===actual);
    let trace={},loadError='';
    if(round.traces[role])try{trace=JSON.parse(await file(round.traces[role],id));}catch(e){loadError=e.message;}
    if(request!==state.request||!node.isConnected)return;
    const steps=(trace.steps||[]).filter(s=>s.step_number!=null);
    const messages=steps.find(s=>s.model_input_messages?.length)?.model_input_messages||[];
    const rows=MemoptTranscript.normalize(trace,selected,actual);
    const stageId=`round-${round.number}-${actual}`;
    html+=`<details class="agent-stage ${actual}" id="${stageId}" data-agent-role="${actual}" open><summary class="stage-header"><span class="stage-number">${index+1}</span><div class="stage-heading"><h3 id="${stageId}-title">${label}<span>${action}</span></h3><p>${explanation}</p></div><span class="stage-status">${esc(agentStatus(trace,!!round.traces[role]))}</span></summary><div class="stage-content"><p class="stage-counts">${rows.filter(r=>r.kind==='assistant').length} model ${rows.filter(r=>r.kind==='assistant').length===1?'turn':'turns'} <span>·</span> ${rows.filter(r=>r.kind==='tool').length} tool calls <span>·</span> chronological order</p>`;
    if(loadError)html+=`<p class="error">${label} trace unavailable: ${esc(loadError)}</p>`;
    html+='<div class="stage-transcript">';
    if(messages.length||trace.tool_schemas||(trace.steps||[]).some(s=>s.task)) {
      html+=promptCard(actual,'system',messages.filter(m=>m.role==='system'),trace.tool_schemas);
      html+=promptCard(actual,'input',messages.filter(m=>m.role==='user'),null,(trace.steps||[]).find(s=>s.task)?.task);
    }
    html+=rows.map(e=>transcriptEvent({...e,schemas:trace.tool_schemas})).join('')||`<p class="empty">No ${label} model turns saved yet.</p>`;
    html+='</div>';
    if(trace.output!=null)html+=`<div class="stage-result"><strong>${role==='finder'?'Finder result':'Agent result'}</strong>${role==='finder'?`<div class="handoff-strategies">${handoffSummary(trace)}</div>`:''}${lazyInspection(label+' result'+(role==='finder'?' → Fixer handoff':' (last submission)'),parsed(trace.output),true)}</div>`;
    if(trace.error)html+=panel(label+' stopped',trace.error);
    html+='</div></details>';
  }
  node.innerHTML=html;
}
async function events(id,run) {
  const p=run.files.find(f=>f.path==='internal/events.jsonl')||run.files.find(f=>f.path==='events.jsonl');
  if(!p)return [];
  return (await file(p.path,id)).split('\n').flatMap(line=>{try{return [JSON.parse(line)];}catch{return [];}}).filter(e=>e.kind==='llm_response');
}
document.addEventListener('toggle',async event=>{
  const detail=event.target;if(!(detail instanceof HTMLDetailsElement)||!detail.open)return;
  const nodes=[...detail.querySelectorAll('[data-file],[data-profile],[data-full-profile],[data-round-transcript],[data-inspection],[data-probe]')].filter(n=>n.closest('details')===detail&&!n.dataset.loaded);
  for(const node of nodes){node.dataset.loaded='true';node.textContent='Loading saved content…';try{
    if(node.hasAttribute('data-round-transcript'))await roundTranscript(node);
    else if(node.hasAttribute('data-inspection')){const saved=state.details.get(node.dataset.inspection);node.innerHTML=saved?(saved.fields?answerPanels(saved.title,saved.value):panel(saved.title,saved.value)):'<p>Refresh to reload this saved content.</p>';}
    else if(node.hasAttribute('data-probe'))node.innerHTML=(await events(state.id,state.run)).map(e=>fold(`Call ${esc(e.call_index)}`,panel('Saved response',e))).join('')||'<p>No saved model responses.</p>';
    else if(node.hasAttribute('data-full-profile'))node.innerHTML=fullProfileView(await file(node.dataset.fullProfile),node.dataset.fullProfile);
    else if(node.hasAttribute('data-profile'))node.innerHTML=panel('read_profile('+node.dataset.round+')',agentProfile(await file(node.dataset.profile),Number(node.dataset.round)));
    else node.innerHTML=node.dataset.binary==='true'?'<p>Binary profiler report. Download to inspect in NVIDIA Nsight.</p>':panel(node.dataset.file,await file(node.dataset.file));
  }catch(e){node.dataset.loaded='';node.innerHTML=`<p class="error">${esc(e.message)} Close and reopen to retry.</p>`;}}
},true);
document.addEventListener('click',e=>{
  const button=e.target.closest('button');if(!button)return;
  if(button.dataset.run)select(button.dataset.run);
  if(button.dataset.jump){const node=$(button.dataset.jump);if(node){node.open=true;node.scrollIntoView({block:'start'});node.classList.add('highlight');setTimeout(()=>node.classList.remove('highlight'),1600);}}
  if(button.hasAttribute('data-fullscreen')){const p=button.closest('.panel');$('dialog-title').textContent=p.querySelector('h3').textContent;$('dialog-content').textContent=p.querySelector('pre').textContent;$('fullscreen').showModal();}
});
$('run-search').addEventListener('input',listRuns);
$('filter').addEventListener('input',()=>{const q=$('filter').value.toLowerCase();document.querySelectorAll('.round').forEach(n=>n.hidden=!n.dataset.search.includes(q));});
$('artifacts').addEventListener('input',e=>{if(e.target.id==='artifact-filter')document.querySelectorAll('#file-list > details').forEach(n=>n.hidden=!n.textContent.toLowerCase().includes(e.target.value.toLowerCase()));});
$('refresh').addEventListener('click',refresh);
$('collapse').addEventListener('click',()=>document.querySelectorAll('main details[open]').forEach(n=>n.open=false));
$('close').addEventListener('click',()=>$('fullscreen').close());
try{state.id=decodeURIComponent(location.hash.slice(1))||null;}catch{state.id=null;}
refresh();
