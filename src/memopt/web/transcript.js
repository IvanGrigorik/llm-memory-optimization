/* Normalize saved traces without changing their recorded order or attribution. */
(function(root) {
  'use strict';
  function reasoning(message) {
    if (typeof message?.reasoning_content === 'string') return message.reasoning_content;
    if (typeof message?.reasoning === 'string') return message.reasoning;
    const blocks = message?.thinking_blocks;
    return Array.isArray(blocks) ? blocks.map(b=>b.thinking||'').filter(Boolean).join('\n\n') || null : null;
  }
  function normalize(trace, responses, role) {
    const steps=(trace.steps||[]).filter(s=>s.step_number!=null);
    const remaining=new Set(responses);
    const linked=new Map();
    for (const step of steps) {
      const start=step.timing?.start_time, end=step.timing?.end_time;
      const matches=responses.filter(e=>Number.isFinite(start)&&Number.isFinite(end)&&e.time>=start&&e.time<=end);
      // An explicit identity is preferred. Historical timestamps must identify
      // exactly one response; never zip unrelated events and steps by position.
      const explicit=step.call_index==null?[]:responses.filter(e=>e.call_index===step.call_index);
      const event=explicit.length===1?explicit[0]:matches.length===1?matches[0]:null;
      if (event && remaining.has(event)) {linked.set(step,event);remaining.delete(event);}
    }
    const result=[];
    const unlinked=[...remaining].sort((a,b)=>(a.time??Infinity)-(b.time??Infinity));
    function assistant(step,event,unmatched=false) {
      const message=step?.model_output_message||{};
      return {kind:'assistant',role,step:step?.step_number,time:event?.time??step?.timing?.start_time,
        reasoning:reasoning(message)??event?.reasoning_content??null,
        content:message.content??step?.model_output??null,
        reasoning_tokens:event?.reasoning_tokens??step?.token_usage?.reasoning_tokens??null,
        usage:step?.token_usage||{input_tokens:event?.input_tokens,output_tokens:event?.output_tokens},
        event,raw:step,unmatched};
    }
    let repairs=0;
    for (const step of trace.steps||[]) {
      // A repair follow-up is saved as a task entry; show the controller's feedback in order.
      if(step.step_number==null){
        if(step.repair)result.push({kind:'repair',role:'controller',index:++repairs,message:step.message??step.context??''});
        else if(step.feedback)result.push({kind:'feedback',role:'controller',message:step.message??''});
        continue;
      }
      const event=linked.get(step);
      const time=event?.time??step.timing?.start_time;
      while(unlinked.length&&Number.isFinite(time)&&unlinked[0].time<time)
        result.push(assistant(null,unlinked.shift(),true));
      if(step.model_output_message!=null||step.model_output!=null||event)
        result.push(assistant(step,event));
      const calls=step.tool_calls||step.model_output_message?.tool_calls||[];
      const outputs=step.tool_results;
      for(const call of calls) {
        const matches=Array.isArray(outputs)?outputs.filter(r=>r.tool_call_id===call.id):[];
        const output=matches.length===1?matches[0]:null;
        const legacy=!Array.isArray(outputs)&&calls.length===1&&step.observations!=null;
        result.push({kind:'tool',role,step:step.step_number,name:call.function?.name||call.name||'Unknown tool',
          call_id:call.id,arguments:call.function?.arguments??call.arguments,
          output:output?.output??(legacy?step.observations:undefined),error:output?.error,
          has_output:!!output||legacy,raw:call});
      }
      if(!Array.isArray(outputs)&&calls.length>1&&step.observations!=null)
        result.push({kind:'combined',role,step:step.step_number,output:step.observations});
      for(const output of outputs||[]) {
        if(!calls.some(c=>c.id===output.tool_call_id))
          result.push({kind:'unlinked_output',role,step:step.step_number,...output});
      }
      if(step.error)result.push({kind:'error',role,step:step.step_number,error:step.error});
    }
    result.push(...unlinked.map(e=>assistant(null,e,true)));
    return result;
  }
  root.MemoptTranscript={normalize};
  if(typeof module!=='undefined'&&module.exports)module.exports=root.MemoptTranscript;
})(globalThis);
