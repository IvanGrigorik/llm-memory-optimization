const assert=require('node:assert/strict');
const {normalize}=require('../src/memopt/web/transcript.js');
const call=(id,name)=>({id,function:{name,arguments:'{}'}});
const steps=[
 {step_number:1,timing:{start_time:10,end_time:20},model_output_message:{content:'',reasoning_content:'Think A'},tool_calls:[call('a','read'),call('b','write')],tool_results:[{tool_call_id:'b',output:'B'},{tool_call_id:'a',output:'A'}]},
 {step_number:2,timing:{start_time:21,end_time:30},model_output_message:{content:'Done',reasoning_content:'Think B'},tool_calls:[call('c','validate')],tool_results:[{tool_call_id:'c',error:'failed'}]}
];
let rows=normalize({steps},[],'fixer');
assert.deepEqual(rows.map(r=>r.kind),['assistant','tool','tool','assistant','tool']);
assert.deepEqual(rows.filter(r=>r.kind==='assistant').map(r=>r.reasoning),['Think A','Think B']);
assert.deepEqual(rows.filter(r=>r.kind==='tool').map(r=>r.output),['A','B',undefined]);
assert.equal(rows.at(-1).error,'failed');
const legacy=JSON.parse(JSON.stringify(steps));
legacy.forEach(s=>{delete s.tool_results;delete s.model_output_message.reasoning_content;});
legacy[0].observations='Combined A and B';legacy[1].observations='Single C';
rows=normalize({steps:legacy},[{time:19,reasoning_content:'Historical A'},{time:29,reasoning_content:'Historical B'}],'finder');
assert.deepEqual(rows.map(r=>r.kind),['assistant','tool','tool','combined','assistant','tool']);
assert.equal(rows[0].reasoning,'Historical A');assert.equal(rows[4].reasoning,'Historical B');
assert.equal(rows[1].has_output,false);assert.equal(rows[3].output,'Combined A and B');assert.equal(rows[5].output,'Single C');
rows=normalize({steps:[{...legacy[0],timing:{}}]},[{time:4,reasoning_content:'Unlinked reasoning'}],'finder');
assert.equal(rows[0].reasoning,null);assert.equal(rows.at(-1).unmatched,true);
assert.equal(rows.at(-1).reasoning,'Unlinked reasoning');
rows=normalize({steps:[legacy[0]]},[{time:12,reasoning_content:'One'},{time:18,reasoning_content:'Two'}],'fixer');
assert.equal(rows.filter(r=>r.unmatched).length,2);assert.equal(rows[0].reasoning,null);
assert.equal(normalize({steps:[{step_number:1,error:'Interrupted'}]},[],'fixer')[0].kind,'error');
assert.equal(normalize({steps:[{...steps[0],model_output_message:{thinking_blocks:[{thinking:'Block reasoning'}]}}]},[],'fixer')[0].reasoning,'Block reasoning');
console.log('Transcript checks passed: ordered reasoning/tool turns, ID attribution, historical matching, combined outputs, missing/ambiguous records, and interrupted steps.');
