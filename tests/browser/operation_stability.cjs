const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {test} = require('node:test');
const source = fs.readFileSync('src/pc_labeling/static/app.js', 'utf8');
function fn(name) {
  const pattern = new RegExp(`(?:async )?function ${name}\\(`);
  const start = source.search(pattern);
  assert.ok(start >= 0, name);
  return source.slice(start, source.indexOf('\n}\n', start) + 3);
}

test('lost start/result connections poll the same operation until done', async () => {
  let starts = [], polls = 0;
  const context = vm.createContext({
    startWait: () => ({update(){}, finish(){}}),
    crypto: {randomUUID: () => 'one-operation'},
    setTimeout: done => done(),
    set3DStatus: () => {},
    api: async (url, options) => {
      if (options?.method === 'POST') {
        starts.push(options.json.operation_id);
        if (starts.length === 1) throw new Error('Failed to fetch');
        return {operation_id: 'one-operation'};
      }
      polls++;
      if (polls === 1) return {status:'running', elapsed_seconds:42};
      if (polls === 2) throw Object.assign(new Error('proxy failed'), {status:502});
      return {status:'done', http_status:200, result:{n_points:22, pending_idx:'cyan'}};
    },
  });
  vm.runInContext(fn('runOperation'), context);
  const result = await vm.runInContext('runOperation("/api/select_points/s", {req_seq:1}, "Selecting")', context);
  assert.equal(result.n_points, 22);
  assert.deepEqual(starts, ['one-operation', 'one-operation']);
  assert.equal(polls, 3);
});

test('server job errors terminate without replaying an edit', async () => {
  const context = vm.createContext({startWait: () => ({update(){}, finish(){}}), crypto:{randomUUID:()=> 'error-job'}, setTimeout:done=>done(), set3DStatus:()=>{},
    api:async (url, opts)=>opts?.method==='POST'?{}:{status:'done',http_status:400,result:{error:'No pending selection'}}});
  vm.runInContext(fn('runOperation'), context);
  await assert.rejects(vm.runInContext('runOperation("/api/filter_ground_label/s", {}, "CSF")',context), /No pending selection/);
});

test('old membership downloads cannot attach to a new tile or changed sample', async () => {
  let complete;
  const context = vm.createContext({state:{sessionId:'old',subInstance:null}, _viewer:{pointMesh:{}},
    _subInstPromise:null, _geometrySeq:1, _membershipSeq:1,
    fetchBinary:()=>new Promise(resolve=>{complete=resolve}), console,
    setTimeout:done=>done()});
  vm.runInContext(fn('decodeInstanceMembership') + fn('ensureSubInstance'), context);
  const waiting = vm.runInContext('ensureSubInstance()',context);
  vm.runInContext('state.sessionId="new"; _geometrySeq++; const newer=Promise.resolve("new"); _subInstPromise=newer;',context);
  const buf = new ArrayBuffer(8); new DataView(buf).setUint32(0,1,true);
  complete(buf);
  assert.equal(await waiting, null);
  assert.equal(context.state.subInstance, null);
  assert.equal(await context._subInstPromise, 'new');
});

test('objects panel collapses independently and the editing box is explicit', () => {
  const html=fs.readFileSync('src/pc_labeling/static/index.html','utf8');
  assert.match(html, /<details class="panel" id="panel-objects" open>/);
  assert.match(html, /<summary>Objects/);
  assert.match(html, /id="btn-clear-edit-region"/);
  assert.match(source, /edit_bounds: _editRegion\?\.rel_bounds \? undefined : _editRegion\?\.bounds/);
  assert.match(source, /edit_bounds_rel: _editRegion\?\.rel_bounds/);
});

test('binary busy responses wait, then report real download progress', async () => {
  let requests=0, progress=[];
  const context=vm.createContext({AbortController, DOMException, Uint8Array,
    setTimeout:(fn,ms)=>setTimeout(fn,ms===750?0:ms), clearTimeout,
    fetch:async()=>{
      requests++;
      if(requests<=5) return {ok:false,status:409,json:async()=>({code:'tile_busy'})};
      const chunks=[new Uint8Array([1,2,3]),new Uint8Array([4,5,6])];
      return {ok:true,headers:{get:()=> '6'},body:{getReader:()=>({read:async()=>chunks.length?{done:false,value:chunks.shift()}:{done:true}})}};
    }});
  vm.runInContext(fn('fetchBinary'),context);
  context.report=p=>progress.push(p);
  const buffer=await vm.runInContext('fetchBinary("/api/points/s", 1000, null, report)',context);
  assert.deepEqual([...new Uint8Array(buffer)],[1,2,3,4,5,6]);
  assert.equal(requests,6);
  assert.equal(progress.filter(p=>p.phase==='busy').length,5);
  assert.equal(progress.at(-1).received,6);
  assert.equal(progress.at(-1).total,6);
});

test('ordinary 409 conflicts are not retried as a busy download', async () => {
  let calls=0;
  const context=vm.createContext({AbortController, DOMException, setTimeout,clearTimeout,
    fetch:async()=>{calls++;return {ok:false,status:409,json:async()=>({error:'Different conflict'})}}});
  vm.runInContext(fn('fetchBinary'),context);
  await assert.rejects(vm.runInContext('fetchBinary("/api/points/s",1000)',context), /Different conflict/);
  assert.equal(calls,1);
});

test('progress stays visible until all active waits complete', () => {
  const elements={
    'work-progress':{hidden:true},
    'work-progress-label':{},
    'work-progress-bar':{value:0,removeAttribute(name){delete this[name]}},
  };
  const context=vm.createContext({document:{getElementById:id=>elements[id]},Date,
    setInterval:()=>1,clearInterval:()=>{}});
  vm.runInContext('const _waits=new Map();let _waitId=0;let _waitTimer=null;'+fn('startWait')+fn('renderWait'),context);
  vm.runInContext('const first=startWait("Preparing tile"); const second=startWait("Downloading");second.update("Downloading", .5)',context);
  assert.equal(elements['work-progress'].hidden,false);
  assert.equal(elements['work-progress-bar'].value,.5);
  vm.runInContext('second.finish()',context);
  assert.equal(elements['work-progress'].hidden,false);
  assert.equal(elements['work-progress-bar'].value,undefined);
  assert.match(elements['work-progress-label'].textContent,/Preparing tile/);
  vm.runInContext('first.finish()',context);
  assert.equal(elements['work-progress'].hidden,true);
});

test('opening polls forward measured progress until ready', async () => {
  const received=[];
  const statuses=[{status:'loading',progress:.4,points_read:500,points_total:1000}, {status:'done',progress:1}];
  const context=vm.createContext({Date, setTimeout:done=>done(), api:async()=>statuses.shift(),setOpenStatus:()=>{}});
  vm.runInContext(fn('pollOpenTask'),context);
  context.report=res=>received.push(res.progress);
  const result=await vm.runInContext('pollOpenTask("task",report)',context);
  assert.equal(result.status,'done');
  assert.deepEqual(received,[.4,1]);
});

test('G creates the editing box once and leaves typing/browser shortcuts alone', () => {
  const start=source.indexOf('document.addEventListener("keydown", e => {\n  if (["INPUT", "SELECT", "TEXTAREA"]');
  assert.ok(start>=0);
  const end=source.indexOf('\n});',start)+4;
  let handler,clicks=0,prevented=0;
  const context=vm.createContext({document:{addEventListener:(name,fn)=>{handler=fn},getElementById:()=>({click:()=>{clicks++}})},
    newClassDialog:{style:{display:'none'}},existingDialog:null});
  const keys=fs.readFileSync('src/pc_labeling/static/keys.js','utf8').replace(/^export /gm,'');
  vm.runInContext(keys+'\nfunction anyOverlayOpen(){return false}\n',context);
  const actions=source.indexOf('const KEY_ACTIONS = {');
  vm.runInContext(source.slice(start,end)+source.slice(actions,source.indexOf('\n};',actions)+4),context);
  const event=extra=>({key:'g',target:{tagName:'DIV'},ctrlKey:false,metaKey:false,altKey:false,repeat:false,preventDefault:()=>prevented++,...extra});
  handler(event());
  assert.equal(clicks,1);
  handler(event({key:'G'}));
  assert.equal(clicks,2);
  handler(event({repeat:true}));
  handler(event({target:{tagName:'INPUT'}}));
  handler(event({target:{tagName:'TEXTAREA'}}));
  handler(event({target:{tagName:'DIV',isContentEditable:true}}));
  handler(event({ctrlKey:true}));
  handler(event({metaKey:true}));
  assert.equal(clicks,2);
  assert.equal(prevented,3);
});

test('ground/index wait bar shows estimated remaining time', async () => {
  const updates=[];
  const statuses=[{status:'running',message:'Preparing spatial index — once per loaded tile',elapsed_seconds:5,estimated_progress:.25,estimated_remaining_seconds:15},
    {status:'running',message:'Preparing spatial index',elapsed_seconds:25,estimated_progress:.95,estimated_remaining_seconds:null,estimate_overrun:true},
    {status:'done',http_status:200,result:{n_points:1}}];
  const context=vm.createContext({crypto:{randomUUID:()=> 'eta'},setTimeout:done=>done(),set3DStatus:()=>{},
    startWait:()=>({update:(...args)=>updates.push(args),finish(){}}),
    api:async(url,opts)=>opts?.method==='POST'?{}:statuses.shift()});
  vm.runInContext(fn('runOperation'),context);
  await vm.runInContext('runOperation("/api/select_points/s",{},"Selecting")',context);
  assert.match(updates[0][0],/~15 s remaining \(25% estimated\)/);
  assert.equal(updates[0][1],.25);
  assert.match(updates[1][0],/taking longer than estimated/);
  assert.equal(updates[1][1],.95);
});

test('editing box toggles off and delayed requests cannot restore it', async () => {
  let resolve,requests=0,active=false;
  const elements={'edit-region-margin':{value:'3'},'edit-region-status':{}};
  const context=vm.createContext({state:{sessionId:'s',editingLabelId:2,focusedLabelId:2},
    document:{getElementById:id=>elements[id]},operationBusy:()=>false,alert:message=>{throw new Error(message)},
    setEditRegionButton:value=>{active=value},drawBoxes:()=>{},
    api:()=>{requests++;return new Promise(done=>{resolve=done})}});
  vm.runInContext('let _editRegion=null;let _editRegionPending=false;let _editRegionRequest=0;'+fn('clearEditRegion')+fn('toggleEditRegion'),context);
  const pending=vm.runInContext('toggleEditRegion()',context);
  await vm.runInContext('toggleEditRegion()',context);
  resolve({bounds:[[0,0,0],[1,1,1]]});
  await pending;
  assert.equal(active,false);
  assert.equal(vm.runInContext('_editRegion',context),null);
  const create=vm.runInContext('toggleEditRegion()',context);
  resolve({bounds:[[0,0,0],[1,1,1]]});
  await create;
  assert.equal(active,true);
  await vm.runInContext('toggleEditRegion()',context);
  assert.equal(active,false);
  assert.equal(requests,2);
  assert.match(fs.readFileSync('src/pc_labeling/static/index.html','utf8'),/id="edit-region-margin"[^>]*value="0\.2"/);
});

test('membership decoder preserves legacy large instance IDs exactly', () => {
  const context=vm.createContext({DataView,Float64Array,Int32Array});
  vm.runInContext(fn('decodeInstanceMembership'),context);
  const wide=new ArrayBuffer(28), view=new DataView(wide);
  view.setUint32(0,3,true);
  [4294967295,4294967296,4294967297].forEach((id,i)=>view.setFloat64(4+8*i,id,true));
  context.buf=wide;
  assert.deepEqual(Array.from(vm.runInContext('decodeInstanceMembership(buf)',context)),[4294967295,4294967296,4294967297]);
  const narrow=new ArrayBuffer(12), small=new DataView(narrow);
  small.setUint32(0,2,true);small.setInt32(4,1,true);small.setInt32(8,18,true);context.buf=narrow;
  assert.deepEqual(Array.from(vm.runInContext('decodeInstanceMembership(buf)',context)),[1,18]);
});

function boxContext(api) {
  let drawn=[];
  const context=vm.createContext({state:{sessionId:'s',editingLabelId:1,focusedLabelId:1,showAllBoxes:true,
      focusBox:null,labels:[{instance_id:1,color:[1,2,3]}],
      bboxes:[{instance_id:1,min:[0,0,0],max:[10,10,10]},{instance_id:2,min:[20,0,0],max:[21,1,1]}]},
    _geometrySeq:1,_bboxRevision:0,_bboxRequestSeq:0,_editRegion:{bounds:[[0,0,0],[15,15,15]],min:[0,0,0],max:[15,15,15]},
    _viewer:{setBoxes:boxes=>{drawn=boxes},clearBoxes:()=>{drawn=[]}},
    segmentsHidden:()=>false,displayColor:label=>label.color,colorReferenceMarkers:()=>{},api,console});
  vm.runInContext(fn('invalidateBboxes')+fn('applyObjectBounds')+fn('drawBoxes')+fn('ensureBboxes'),context);
  return {context,drawn:()=>drawn};
}

test('preview box overrides cached bounds, preserves the work region, and Discard restores committed bounds', () => {
  const {context,drawn}=boxContext();
  vm.runInContext('applyObjectBounds(1,{bbox_min:[1,1,1],bbox_max:[2,2,2]},true)',context);
  assert.deepEqual(Array.from(drawn().find(b=>b.instance_id===1).max),[2,2,2]);
  assert.deepEqual(Array.from(drawn().find(b=>b.instance_id===2).max),[21,1,1]);
  assert.deepEqual(Array.from(drawn().at(-1).max),[15,15,15]);
  vm.runInContext('applyObjectBounds(1,{bbox_min:null,bbox_max:null},true)',context);
  assert.equal(drawn().some(b=>b.instance_id===1),false);
  vm.runInContext('state.editingLabelId=null;state.focusedLabelId=null;state.focusBox=null;drawBoxes()',context);
  assert.deepEqual(Array.from(drawn().find(b=>b.instance_id===1).max),[10,10,10]);
});

test('a late pre-edit box response cannot replace newly accepted bounds', async () => {
  let finish;
  const {context,drawn}=boxContext(()=>new Promise(resolve=>{finish=resolve}));
  const pending=vm.runInContext('ensureBboxes(true)',context);
  vm.runInContext('invalidateBboxes();applyObjectBounds(1,{bbox_min:[1,1,1],bbox_max:[3,3,3]})',context);
  finish({boxes:[{instance_id:1,min:[0,0,0],max:[10,10,10]}]});
  await pending;
  assert.deepEqual(Array.from(drawn().find(b=>b.instance_id===1).max),[3,3,3]);
});

test('newer box requests win even when older replies arrive last', async () => {
  const finish=[];
  const {context,drawn}=boxContext(()=>new Promise(resolve=>{finish.push(resolve)}));
  const first=vm.runInContext('ensureBboxes(true)',context);
  const second=vm.runInContext('ensureBboxes(true)',context);
  finish[1]({boxes:[{instance_id:1,min:[0,0,0],max:[4,4,4]}]});
  await second;
  finish[0]({boxes:[{instance_id:1,min:[0,0,0],max:[10,10,10]}]});
  await first;
  assert.deepEqual(Array.from(drawn().find(b=>b.instance_id===1).max),[4,4,4]);
});

test('first edit upgrades to RGB without toggling, even before membership is ready', async () => {
  let finish;
  const attr={array:new Float32Array(6),needsUpdate:false};
  const state={sessionId:'tile',subRgb:null,editContext:'rgb',editingLabelId:1,indices:new Uint32Array([0])};
  const context=vm.createContext({state,_viewer:{pointMesh:{geometry:{attributes:{color:attr}}}},
    _subRgbPromise:null,_geometrySeq:1,_colorRefreshSeq:0,TINT_SELECTION:.5,
    _currentEditIdx:()=>state.indices,_rgbTintReady:()=>false,
    fetchBinary:()=>new Promise(resolve=>{finish=resolve}),console,setTimeout:done=>done()});
  vm.runInContext(fn('_paintPoint')+fn('_paintPending')+fn('ensureSubRgb'),context);
  const pending=vm.runInContext('ensureSubRgb()',context);
  vm.runInContext('_paintPending(state.indices)',context); // load_label fallback before RGB arrives
  assert.ok(attr.array[3]<.05);
  const buf=new ArrayBuffer(10);new DataView(buf).setUint32(0,2,true);
  new Uint8Array(buf,4).set([255,0,0,0,255,0]);finish(buf);await pending;
  assert.equal(attr.array[4],1); // other point now shows RGB at full brightness
  assert.equal(attr.array[2],1); // selected point stays cyan
});

test('RGB completion follows the latest object and respects changed context/geometry', async () => {
  for (const change of ['object','hidden','geometry']) {
    let finish;
    const attr={array:new Float32Array(6),needsUpdate:false};
    const state={sessionId:'tile',subRgb:null,editContext:'rgb',editingLabelId:1,indices:new Uint32Array([0])};
    const context=vm.createContext({state,_viewer:{pointMesh:{geometry:{attributes:{color:attr}}}},
      _subRgbPromise:null,_geometrySeq:1,_colorRefreshSeq:0,TINT_SELECTION:.5,
      _currentEditIdx:()=>state.indices,_rgbTintReady:()=>false,
      fetchBinary:()=>new Promise(resolve=>{finish=resolve}),console,setTimeout:done=>done()});
    vm.runInContext(fn('_paintPoint')+fn('_paintPending')+fn('ensureSubRgb'),context);
    const pending=vm.runInContext('ensureSubRgb()',context);
    if(change==='object'){state.editingLabelId=2;state.indices=new Uint32Array([1]);}
    if(change==='hidden')state.editContext='hide';
    if(change==='geometry')vm.runInContext('_geometrySeq++',context);
    const buf=new ArrayBuffer(10);new DataView(buf).setUint32(0,2,true);
    new Uint8Array(buf,4).set([255,0,0,0,255,0]);finish(buf);await pending;
    if(change==='object'){assert.equal(attr.array[0],1);assert.equal(attr.array[5],1);}
    else assert.equal(attr.needsUpdate,false);
    if(change==='geometry')assert.equal(state.subRgb,null);
  }
});

test('editing box is drawn from the cached object box without a request', async () => {
  let requests=0,active=false;
  const elements={'edit-region-margin':{value:'0.5'},'edit-region-status':{}};
  const context=vm.createContext({state:{sessionId:'s',editingLabelId:2,focusedLabelId:2,
      bboxes:[{instance_id:2,min:[1,2,3],max:[4,5,6]}]},
    document:{getElementById:id=>elements[id]},operationBusy:()=>false,alert:message=>{throw new Error(message)},
    setEditRegionButton:value=>{active=value},drawBoxes:()=>{},
    api:()=>{requests++;return new Promise(()=>{})}});
  vm.runInContext('let _editRegion=null;let _editRegionPending=false;let _editRegionRequest=0;'+fn('clearEditRegion')+fn('toggleEditRegion'),context);
  await vm.runInContext('toggleEditRegion()',context);
  assert.equal(requests,0);
  assert.equal(active,true);
  assert.deepEqual(JSON.parse(vm.runInContext('JSON.stringify(_editRegion.rel_bounds)',context)),[[0.5,1.5,2.5],[4.5,5.5,6.5]]);
  await vm.runInContext('toggleEditRegion()',context);
  assert.equal(active,false);
});

function editBoxContext(state, margin='0.2') {
  const elements={'edit-region-margin':{value:margin},'edit-region-status':{}};
  const context=vm.createContext({state, document:{getElementById:id=>elements[id]},operationBusy:()=>false,
    alert:message=>{throw new Error(message)},setEditRegionButton:()=>{},drawBoxes:()=>{},api:()=>new Promise(()=>{})});
  vm.runInContext('let _editRegion=null;let _editRegionPending=false;let _editRegionRequest=0;'+
    fn('clearEditRegion')+fn('toggleEditRegion')+fn('dropStaleEditRegion')+fn('nudgeEditMargin'),context);
  return {context, elements};
}

test('the editing box is dropped once its object is no longer the edit target', async () => {
  const state={sessionId:'s',editingLabelId:2,focusedLabelId:2,bboxes:[{instance_id:2,min:[0,0,0],max:[1,1,1]}]};
  const {context}=editBoxContext(state);
  await vm.runInContext('toggleEditRegion()',context);
  vm.runInContext('dropStaleEditRegion()',context);
  assert.ok(vm.runInContext('_editRegion',context), 'kept while its object is edited');
  state.editingLabelId=null; state.focusedLabelId=null;   // accepted / new object
  vm.runInContext('dropStaleEditRegion()',context);
  assert.equal(vm.runInContext('_editRegion',context),null);
  const src=fs.readFileSync('src/pc_labeling/static/app.js','utf8');
  for (const name of ['acceptLabel','discardSelection','startNewInstance','deleteLabel','_exitEditIfLabel'])
    assert.match(fn(name), /clearEditRegion\(\)/, name);
  assert.match(src, /dropStaleEditRegion\(\);\n\s*const lasso = \{/);
});

test('[ and ] change the margin by 0.05 m and an active box follows', async () => {
  const state={sessionId:'s',editingLabelId:2,focusedLabelId:2,bboxes:[{instance_id:2,min:[0,0,0],max:[1,1,1]}]};
  const {context,elements}=editBoxContext(state,'0.2');
  await vm.runInContext('nudgeEditMargin(0.05)',context);
  assert.equal(elements['edit-region-margin'].value,'0.25');
  assert.equal(vm.runInContext('_editRegion',context),null, 'no box is created by a nudge');
  await vm.runInContext('toggleEditRegion()',context);
  await vm.runInContext('nudgeEditMargin(-0.05)',context);
  await vm.runInContext('nudgeEditMargin(-0.05)',context);
  assert.equal(elements['edit-region-margin'].value,'0.15');
  assert.deepEqual(JSON.parse(vm.runInContext('JSON.stringify(_editRegion.rel_bounds)',context)),[[-0.15,-0.15,-0.15],[1.15,1.15,1.15]]);
  elements['edit-region-margin'].value='0.02';
  await vm.runInContext('nudgeEditMargin(-0.05)',context);
  assert.equal(elements['edit-region-margin'].value,'0.00');
});

test('a rebound key runs the action and frees the old key; the change is stored', () => {
  const store={};
  const context=vm.createContext({localStorage:{getItem:k=>store[k]??null,setItem:(k,v)=>{store[k]=v}}});
  const keys=fs.readFileSync('src/pc_labeling/static/keys.js','utf8').replace(/^export /gm,'');
  vm.runInContext(keys,context);
  const ev=(key,extra={})=>({key,ctrlKey:false,metaKey:false,altKey:false,shiftKey:false,...extra});
  const act=e=>{context.e=e;return vm.runInContext('actionFor(e)',context)};
  assert.equal(act(ev('N',{shiftKey:true})),'newObject');
  assert.equal(act(ev('Z',{ctrlKey:true,shiftKey:true})),'redo');
  assert.equal(act(ev('z',{metaKey:true})),'undo');
  vm.runInContext('setKey("newObject","a")',context);        // "a" was Accept
  assert.equal(act(ev('a')),'newObject');
  assert.equal(act(ev('n')),null);
  assert.deepEqual(JSON.parse(Object.values(store)[0]),{newObject:['a'],accept:[]});
  vm.runInContext('resetKeys()',context);
  assert.equal(act(ev('a')),'accept');
  assert.equal(vm.runInContext('formatKey("Ctrl+Shift+z")',context),'Ctrl+Shift+Z');
});
