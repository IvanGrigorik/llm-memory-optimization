// Run against `memopt serve`: NODE_PATH=<playwright node_modules> node tests/viewer_browser.cjs
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox']});
 try {
 const page=await browser.newPage({viewport:{width:1512,height:1050}});
 const errors=[];page.on('pageerror',e=>errors.push(e.message));
 const url=process.env.VIEWER_URL||'http://127.0.0.1:8765';
 await page.goto(url+(process.env.VIEWER_RUN?'#'+encodeURIComponent(process.env.VIEWER_RUN):''));
 await page.locator('[data-transcript-event]').first().waitFor();
 assert.ok(await page.locator('.run').count()>0);
 assert.equal(await page.getByText(/Provider responses & reasoning/).count(),0);
 assert.equal(await page.locator('.phase.finder,.phase.fixer').count(),0);
 const first=page.locator('.conversation').first();
 const expected=process.env.VIEWER_SINGLE_AGENT?['single_agent']:['finder','fixer'];
 assert.deepEqual(await first.locator('.agent-stage').evaluateAll(ns=>ns.map(n=>n.dataset.agentRole)),expected);
 for(const role of expected) {
   const stage=first.locator(`.agent-stage[data-agent-role="${role}"]`);
   assert.equal(await stage.locator('.stage-heading h3').isVisible(),true);
   assert.equal(await stage.locator('.stage-heading p').isVisible(),true);
   assert.equal(await stage.locator('.stage-transcript').count(),1);
 }
 const round=page.locator('.round').first();
 const nav=round.locator('.round-stages');
 assert.equal(await nav.getByRole('button').count(),expected.length+1);
 const lastRole=expected.at(-1);
 await nav.locator(`[data-stage-jump$="-${lastRole}"]`).click();
 assert.equal(await first.locator(`.agent-stage[data-agent-role="${lastRole}"]`).evaluate(n=>n===document.activeElement),true);
 if(!process.env.VIEWER_SINGLE_AGENT) assert.equal(await first.locator('.handoff-connector strong').textContent(),'Finder → Fixer');
 const kinds=await first.locator('.stage-transcript > [data-transcript-event]').evaluateAll(nodes=>nodes.map(n=>n.dataset.kind));
 const response=kinds.indexOf('assistant'),tool=kinds.indexOf('tool');
 assert.ok(response>=0&&tool>response,'A model turn precedes its tools');
 const promptStage=first.locator('.agent-stage').first();
 assert.equal(await promptStage.locator('[data-kind="prompt"]').count(),2);
 for(const [type,title] of [['system','System prompt'],['input','Input prompt']]) {
   const card=promptStage.locator(`[data-prompt="${type}"]`);
   await card.locator(':scope > details > summary').click();
   const body=card.locator('.prompt-panel pre');
   const value=await body.textContent();
   assert.ok(value.length>0);
   assert.equal(await body.evaluate(n=>getComputedStyle(n).overflowY),'auto');
   assert.ok(await body.evaluate(n=>parseFloat(getComputedStyle(n).maxHeight)>0));
   await card.locator('.prompt-panel [data-fullscreen]').click();
   assert.equal(await page.locator('dialog').evaluate(n=>n.open),true);
   assert.equal(await page.locator('#dialog-title').textContent(),title);
   assert.equal(await page.locator('#dialog-content').textContent(),value);
   await page.keyboard.press('Escape');
   assert.equal(await page.locator('dialog').evaluate(n=>n.open),false);
 }
 const toolCard=first.locator('[data-kind="tool"]').first();
 await toolCard.locator(':scope > details > summary').click();
 assert.ok(await toolCard.locator('pre').count()>0);
 if(process.env.VIEWER_SEQUENCE_FIXTURE) {
   const fixer=first.locator('[data-role="fixer"][data-transcript-event]');
   assert.deepEqual(await fixer.evaluateAll(nodes=>nodes.map(n=>n.dataset.kind)),['prompt','prompt','assistant','tool','tool','assistant','tool','assistant']);
   const modelRows=first.locator('[data-role="fixer"][data-kind="assistant"]');
   await modelRows.nth(0).locator(':scope > details > summary').click();
   await modelRows.nth(1).locator(':scope > details > summary').click();
   assert.ok((await modelRows.nth(0).textContent()).includes('Think before reading'));
   assert.ok((await modelRows.nth(1).textContent()).includes('Think before validation'));
   assert.equal(await page.locator('script[data-injected]').count(),0);
 }
 await page.getByRole('button',{name:'Collapse all',exact:true}).click();
 assert.equal(await page.locator('main details[open]').count(),0);
 await page.locator('[data-jump="round-1"]').click();
 assert.equal(await page.locator('#round-1').evaluate(n=>n.open),true);
 await page.locator('#filter').fill('no-such-strategy-xyz');
 assert.equal(await page.locator('.round:visible').count(),0);
 await page.locator('#filter').fill('');
 await page.screenshot({path:`/tmp/memopt-viewer-${process.env.VIEWER_RUN||'default'}-desktop.png`,fullPage:true});
 await page.setViewportSize({width:390,height:844});
 assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
 await page.screenshot({path:`/tmp/memopt-viewer-${process.env.VIEWER_RUN||'default'}-mobile.png`,fullPage:true});
 await page.getByRole('button',{name:'↻ Refresh'}).click();
 await page.locator('[data-transcript-event]').first().waitFor();
 assert.deepEqual(errors,[]);
 console.log('Browser checks passed: sequential response/tool rows, prompt inspection, fullscreen, collapse, round navigation, refresh, and mobile layout.');
 } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
