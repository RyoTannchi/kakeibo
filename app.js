// タンチの家計簿 — app logic. Loaded as a separate file so the Content-Security-Policy can forbid inline scripts.
{
const APP_VERSION='2026.12.14';
const CATS=['食料品','外食','コンビニ','日用品・薬','医療','交通・車','旅行','衣服・美容','娯楽','通販','ライブ・フェス','その他'];
const COL={'通販':'#b5651d','ライブ・フェス':'#e64ca5','食料品':'#2fbf71','外食':'#f28e2b','コンビニ':'#e0b400','日用品・薬':'#4e79a7','医療':'#e15759','交通・車':'#76b7b2','旅行':'#9c6ade','衣服・美容':'#ff9da7','娯楽':'#b07aa1','その他':'#9a9a9a'};
const RULES=[
 ['その他',['銀行','atm']],
 ['ライブ・フェス',['ぴあ','eplus','イープラス','ローチケ','ローソンチケット','チケットボード','tixplus','チケジャム','ticketjam','zepp','フェス','festival','fes','ライブハウス','livehouse','武道館','livenation']],
 ['旅行',['航空','コウクウ','airline','ホテル','じゃらん','楽天トラベル','airbnb']],
 ['通販',['amazon','アマゾン','楽天市場','rakuten','楽天ブックス','yahoo','ヤフー','zozo','メルカリ','mercari','shein','qoo10','lohaco','ヨドバシ.com','ヨドバシドットコム','au pay マーケット','paypayモール','ペイペイモール','temu','aliexpress','ラクマ']],
 ['交通・車',['タイムズカー','ハイウェイ','sa・pa','etc','ネクスコ','eneos','出光','コスモ','jr','suica','pasmo','タクシー','パーキング']],
 ['日用品・薬',['スギ薬局','ココカラ','富士薬品','ダイソー','セリア','マツモトキヨシ','ウエルシア','ツルハ','サンドラッグ','ニトリ','無印']],
 ['医療',['クリニック','医療','病院','薬局','歯科','皮フ科','皮膚科','医院']],
 ['コンビニ',['ファミリーマート','セブン','ローソン','newdays','ミニストップ']],
 ['食料品',['カスミ','マルエツ','ベイシア','コープ','ツルヤ','イオン','西友','ライフ','ヤオコー','業務スーパー','成城石井']],
 ['外食',['ラーメン','松屋','マクドナルド','スターバックス','うどん','ダイニング','閣','王府井','吉野家','すき家','プリン','カフェ','珈琲','食堂','レストラン','モスバーガー','ガスト']],
 ['衣服・美容',['hair','ヘア','洋服','warehouse','ユニクロ','プリンスショッピン','プリンス・ショッピン','サロン','ららぽーと']],
 ['娯楽',['ディズニー','サウナ','映画','シネマ','カラオケ','spotify','netflix']]
];
const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);
const yen=n=>(n<0?'−':'')+'¥'+Math.abs(Math.round(n)).toLocaleString('ja-JP');
const S={stmts:{},cfg:{rules:{}},month:null,filter:null,q:'',shown:40,mode:'none',loading:true,sort:(()=>{try{const v=localStorage.getItem('kakeibo-sort');return v==='desc'||v==='asc'?v:'date'}catch(e){return 'date'}})(),year:null,period:(()=>{try{return localStorage.getItem('kakeibo-period')==='year'?'year':'month'}catch(e){return 'month'}})(),view:(()=>{try{return localStorage.getItem('kakeibo-view')==='shop'?'shop':'cat'}catch(e){return 'cat'}})()};
let store=null,toastT;

function toast(m){const t=$('toast');t.textContent=m;t.classList.add('show');clearTimeout(toastT);toastT=setTimeout(()=>t.classList.remove('show'),3200)}
// ---- classification: manual choice > keyword rules > on-device AI (naive Bayes on character n-grams)
function ruleCat(store){const n=store.normalize('NFKC').toLowerCase().replace(/\s+/g,'');for(const[c,k]of RULES)if(k.some(w=>n.includes(w.replace(/\s+/g,''))))return c;return null}
function manualCat(store){const r=S.cfg.rules[store];return r&&CATS.includes(r)?r:null}
function feats(store){const t=store.normalize('NFKC').toLowerCase().replace(/株式会社|\(株\)/g,'').replace(/[\s\d()\[\]{}\-・.,、。&'"!?#/:;*+_~|<>（）「」【】]/g,'');const o=new Set();if(t.length===1)o.add(t);for(let k=2;k<=3;k++)for(let i=0;i+k<=t.length;i++)o.add(t.slice(i,i+k));return [...o]}
const AI={src:null,rules:null,M:null,cache:new Map()};
function aiModel(){
 if(AI.src===S.stmts&&AI.rules===S.cfg.rules&&AI.M)return AI.M;
 const names=new Map();for(const st of Object.values(S.stmts))for(const r of(st.rows||[]))if(!names.has(skey(r.s)))names.set(skey(r.s),r.s);
 for(const x in S.cfg.rules)if(!names.has(skey(x)))names.set(skey(x),x);
 const C={},V=new Set();let D=0,nm=0,nr=0;
 for(const s of names.values()){let c=manualCat(s),w=3;if(c)nm++;else{c=ruleCat(s);w=1;if(c)nr++}if(!c)continue;
  const o=C[c]||(C[c]={d:0,t:0,f:{}});o.d+=w;D+=w;for(const f of feats(s)){o.f[f]=(o.f[f]||0)+w;o.t+=w;V.add(f)}}
 AI.src=S.stmts;AI.rules=S.cfg.rules;AI.cache=new Map();AI.M={C,V,D,nm,nr,K:Object.keys(C).length};return AI.M}
function aiPredict(store){
 const M=aiModel();if(M.K<2)return null;
 const fs=feats(store).filter(f=>M.V.has(f));if(fs.length<2)return null;
 const a=0.5,Vn=M.V.size,sc=[];
 for(const c in M.C){const o=M.C[c];let l=Math.log((o.d+1)/(M.D+M.K));for(const f of fs)l+=Math.log(((o.f[f]||0)+a)/(o.t+a*Vn));sc.push([c,l])}
 sc.sort((x,y)=>y[1]-x[1]);const mx=sc[0][1],z=sc.reduce((t,[,l])=>t+Math.exp(l-mx),0);
 return {c:sc[0][0],p:1/z,hits:fs.length}}
function classify(store){
 aiModel();if(AI.cache.has(store))return AI.cache.get(store);
 let r;const m=manualCat(store);
 if(m)r={c:m,src:'manual'};else{const k=ruleCat(store);if(k)r={c:k,src:'rule'};else{const p=aiPredict(store);r=p&&p.p>=0.6?{c:p.c,src:'ai',p:p.p}:{c:'その他',src:'none'}}}
 AI.cache.set(store,r);return r}
function catOf(store){return classify(store).c}
function rows(){return Object.values(S.stmts).flatMap(st=>(st.rows||[]).map(r=>({...r,pay:st.pay})))}
function monthsOf(rs){return [...new Set(rs.map(r=>r.d.slice(0,7)))].sort()}
const mName=m=>{const[y,mo]=m.split('-');return y+'年'+(+mo)+'月'};

const SHOPCOL=['#4e79a7','#f28e2b','#e15759','#76b7b2','#2fbf71','#e0b400','#9c6ade','#ff9da7','#b07aa1'];
const skey=x=>x.normalize('NFKC').replace(/\s+/g,' ').trim();
function groups(mr){
 const m={};
 if(S.view==='shop'){
  mr.forEach(r=>{const k=skey(r.s),g=m[k]||(m[k]={k,label:k,v:0,n:0});g.v+=r.a;g.n++});
  const arr=Object.values(m).sort((a,b)=>b.v-a.v),top=arr.slice(0,9),rest=arr.slice(9);
  top.forEach((g,i)=>g.col=SHOPCOL[i]);
  if(rest.length)top.push({k:'__other',label:'その他のお店（'+rest.length+'店）',v:rest.reduce((t,g)=>t+g.v,0),n:rest.reduce((t,g)=>t+g.n,0),col:'#9a9a9a',keys:new Set(rest.map(g=>g.k))});
  top.count=arr.length;return top}
 mr.forEach(r=>{const c=catOf(r.s),g=m[c]||(m[c]={k:c,label:c,v:0,n:0,col:COL[c]});g.v+=r.a;g.n++});
 const arr=Object.values(m).sort((a,b)=>b.v-a.v);arr.count=arr.length;return arr}
function inGroup(r,gs){
 if(!S.filter)return true;
 if(S.view==='shop'){const k=skey(r.s);if(S.filter==='__other'){const o=gs.find(g=>g.k==='__other');return !!(o&&o.keys.has(k))}return k===S.filter}
 return catOf(r.s)===S.filter}
function drawPie(gs,pos,tot,pct){
 const C=100,R0=96,R1=60,pt=(r,a)=>(C+r*Math.cos(a)).toFixed(2)+' '+(C+r*Math.sin(a)).toFixed(2);
 let a=-Math.PI/2,h='';
 for(const g of gs){const v=Math.max(0,g.v);if(!v||!pos)continue;const sw=Math.min(v/pos,0.99999)*Math.PI*2,b=a+sw,L=sw>Math.PI?1:0;
  h+='<path data-k="'+esc(g.k)+'" class="'+(S.filter&&S.filter!==g.k?'dim':'')+'" fill="'+g.col+'" d="M'+pt(R0,a)+'A'+R0+' '+R0+' 0 '+L+' 1 '+pt(R0,b)+'L'+pt(R1,b)+'A'+R1+' '+R1+' 0 '+L+' 0 '+pt(R1,a)+'Z"><title>'+esc(g.label+' '+yen(g.v)+' '+pct(g)+'%')+'</title></path>';a=b}
 const f=S.filter?gs.find(g=>g.k===S.filter):null;
 let t1=f?f.label:'合計';if(t1.length>11)t1=t1.slice(0,10)+'…';
 const t2=yen(f?f.v:tot),t3=f?pct(f)+'%・'+f.n+'回':gs.count+(S.view==='shop'?'店':'ジャンル');
 h+='<text x="100" y="86" font-size="12" style="fill:var(--mut)">'+esc(t1)+'</text><text x="100" y="108" font-size="'+(t2.length>9?17:20)+'" font-weight="700">'+esc(t2)+'</text><text x="100" y="126" font-size="12" style="fill:var(--mut)">'+esc(t3)+'</text>';
 $('pie').innerHTML='<svg viewBox="0 0 200 200" role="img" aria-label="'+(S.view==='shop'?'お店別':'ジャンル別')+'の支出の円グラフ">'+h+'</svg>';
}
function render(){
 const all=rows(),ms=monthsOf(all),has=all.length>0;
 $('heroData').hidden=!has;$('heroEmpty').hidden=has||S.loading;$('main').hidden=!has;
 renderStmts();renderAI();
 $('mode').textContent='データはこのスマホの中だけに保存され、外部には送信されません。'+(S.persist===false?'アプリをインストールすると消えにくくなります。':'');
 if(!has)return;
 if(!S.month||!ms.includes(S.month))S.month=ms[ms.length-1];
 const ys=[...new Set(ms.map(m=>m.slice(0,4)))],Y=S.period==='year';
 if(!S.year||!ys.includes(S.year))S.year=S.month.slice(0,4);
 for(const b of $('per').children)b.setAttribute('aria-pressed',String(b.dataset.p===S.period));
 const keys=Y?ys:ms,cur=Y?S.year:S.month,i=keys.indexOf(cur);
 $('prev').disabled=i<=0;$('next').disabled=i>=keys.length-1;
 $('prev').setAttribute('aria-label',Y?'前の年':'前の月');$('next').setAttribute('aria-label',Y?'次の年':'次の月');
 $('mlabel').textContent=Y?S.year+'年':mName(S.month);
 const sumOf=k=>all.filter(r=>r.d.startsWith(k)).reduce((t,r)=>t+r.a,0);
 const mr=all.filter(r=>r.d.startsWith(cur)),tot=mr.reduce((t,r)=>t+r.a,0);
 $('total').textContent=yen(tot);
 const sub=[['件数',mr.length+'件']];
 const pk=Y?String(+S.year-1):(()=>{let[y,m]=S.month.split('-').map(Number);m--;if(!m){m=12;y--}return y+'-'+String(m).padStart(2,'0')})();
 if(keys.includes(pk)){const d=tot-sumOf(pk);sub.push([Y?'前年比':'前月比',(d>=0?'+':'')+yen(d)])}
 if(Y){const n=new Set(mr.map(r=>r.d.slice(0,7))).size;if(n)sub.push(['月平均',yen(tot/n)+'（'+n+'か月分）'])}
 const big=mr.slice().sort((a,b)=>b.a-a.a)[0];if(big)sub.push(['最大の支出',big.s+' '+yen(big.a)]);
 if(!Y){const pays=[...new Set(mr.map(r=>r.pay))].filter(p=>p&&p[0]!=='u').sort();if(pays.length)sub.push(['引き落とし日',pays.map(p=>(+p.slice(5,7))+'/'+(+p.slice(8))).join('・')])}
 $('sub').innerHTML=sub.map(([l,v])=>'<span><b>'+esc(l)+'</b><i>'+esc(v)+'</i></span>').join('');
 // categories
 const gs=groups(mr),pos=gs.reduce((t,g)=>t+Math.max(0,g.v),0);
 if(S.filter&&!gs.some(g=>g.k===S.filter))S.filter=null;
 const pct=g=>{const v=pos?Math.max(0,g.v)/pos*100:0;return v>0&&v<1?'<1':Math.round(v)};
 for(const b of $('seg').children)b.setAttribute('aria-pressed',String(b.dataset.v===S.view));
 $('cats').innerHTML=gs.map(g=>'<button class="cat'+(S.filter===g.k?' on':'')+'" data-k="'+esc(g.k)+'"><span class="nm"><i class="sw" style="background:'+g.col+'"></i>'+esc(g.label)+'<span class="n">'+g.n+'回</span></span><span class="v num">'+esc(yen(g.v))+'</span><span class="p num">'+pct(g)+'%</span></button>').join('');
 drawPie(gs,pos,tot,pct);
 // trend
 const tm=Y?Array.from({length:12},(_,k)=>S.year+'-'+String(k+1).padStart(2,'0')):ms.slice(-12),tv=tm.map(sumOf),tx=Math.max(1,...tv),top=tv.indexOf(Math.max(...tv));
 const short=v=>yen(v).replace(/,\d{3}$/,'k');
 $('trend').innerHTML=tm.map((m,k)=>{const on=Y?tv[k]!==0:m===S.month,lab=Y?k===top&&tv[k]>0:m===S.month;
  return '<button class="col'+(on?' on':'')+'" data-m="'+esc(m)+'"'+(ms.includes(m)?'':' disabled')+' aria-label="'+esc(mName(m)+' '+yen(tv[k]))+'"><i style="height:'+(Math.max(0,tv[k])/tx*100).toFixed(1)+'%;position:relative">'+(lab?'<span class="num" style="left:50%;transform:translateX(-50%)">'+esc(short(tv[k]))+'</span>':'')+'</i></button>'}).join('');
 $('tlab').innerHTML=tm.map(m=>'<span>'+(+m.slice(5))+'月</span>').join('');
 $('tnote').textContent=Y?S.year+'年の月ごとの支出。棒をタップするとその月の明細を表示します。':'利用日の月で集計。棒をタップするとその月を表示します。';
 // list
 const fg=S.filter&&gs.find(g=>g.k===S.filter);
 $('chip').innerHTML=fg?'<span class="chip">'+esc(fg.label)+'<button id="clr" aria-label="絞り込みを解除">×</button></span>':'';
 const q=S.q.normalize('NFKC').toLowerCase();
 const lr=mr.filter(r=>inGroup(r,gs)&&(!q||r.s.normalize('NFKC').toLowerCase().includes(q))).sort(S.sort==='desc'?(a,b)=>b.a-a.a||b.d.localeCompare(a.d):S.sort==='asc'?(a,b)=>a.a-b.a||b.d.localeCompare(a.d):(a,b)=>b.d.localeCompare(a.d)||b.a-a.a);
 for(const b of $('sort').children)b.setAttribute('aria-pressed',String(b.dataset.o===S.sort));
 const opts=c=>CATS.map(x=>'<option'+(x===c?' selected':'')+'>'+x+'</option>').join('');
 const WD='日月火水木金土',dl=d=>{const[y,m,dd]=d.split('-').map(Number);return m+'月'+dd+'日（'+WD[new Date(y,m-1,dd).getDay()]+'）'};
 let last='',html='';
 for(const r of lr.slice(0,S.shown)){
  if(S.sort==='date'&&r.d!==last){html+='<div class="dhead">'+dl(r.d)+'</div>';last=r.d}
  const k=classify(r.s),c=k.c,tag=k.src==='ai'?'<b class="ai">AI推定 '+Math.min(99,Math.round(k.p*100))+'%</b>':k.src==='manual'?'<b class="ai man">手動</b>':'';
  html+='<div class="tx"><span class="ic" style="background:'+COL[c]+'" aria-hidden="true">'+esc(c[0])+'</span><span class="nm">'+esc(r.s.normalize('NFKC'))+'</span><span class="a num">'+esc(yen(r.a))+'<small>'+esc(r.m||'')+'</small></span><span class="meta">'+(S.sort==='date'?'':'<span class="dt">'+(+r.d.slice(5,7))+'/'+(+r.d.slice(8))+'</span>')+'<select class="catsel" data-s="'+esc(r.s)+'" aria-label="ジャンル">'+opts(c)+'</select>'+tag+'</span></div>'}
 $('list').innerHTML=lr.length?html:'<p class="note">該当する明細はありません。</p>';
 $('more').hidden=lr.length<=S.shown;
}
function renderAI(){
 const M=aiModel(),seen=new Set();let n=0;
 for(const st of Object.values(S.stmts))for(const r of(st.rows||[])){const k=skey(r.s);if(seen.has(k))continue;seen.add(k);if(classify(r.s).src==='ai')n++}
 $('aiinfo').textContent=M.K<2?'明細を取り込むと、このスマホの中で学習を始めます。':'店名の文字の並びから、キーワードに当てはまらない店のジャンルを推定します。学習データ：'+(M.nm+M.nr)+'店（手で直した '+M.nm+'店・キーワードで分かった '+M.nr+'店）。いまAIが分類している店：'+n+'店。明細のジャンルを手で直すほど賢くなります。学習も推定もこのスマホの中だけで行います。'}
function renderStmts(){
 const ids=Object.keys(S.stmts).sort().reverse();
 $('stmts').innerHTML=ids.length?ids.map(id=>{const st=S.stmts[id],rs=st.rows||[],u=rs.reduce((s,r)=>s+r.a,0),ad=rs.reduce((s,r)=>s+(r.adj||0),0);
  return '<div class="st"><div><b>'+esc((st.pay||'').replace(/-/g,'/'))+' 支払分</b><small style="font-variant-numeric:tabular-nums">'+rs.length+'件・利用 '+esc(yen(u))+(ad?'・調整 '+esc(yen(ad))+'・請求 '+esc(yen(u+ad)):'')+'</small></div><button class="btn del" data-del="'+esc(id)+'">削除</button></div>'}).join(''):'<p class="note">まだありません。</p>';
}

// ---- storage (IndexedDB, localStorage fallback)
function idb(){return new Promise((res,rej)=>{const r=indexedDB.open('kakeibo',1);r.onupgradeneeded=()=>r.result.createObjectStore('kv');r.onsuccess=()=>{const d=r.result;res({get:k=>new Promise((ok,ng)=>{const q=d.transaction('kv').objectStore('kv').get(k);q.onsuccess=()=>ok(q.result);q.onerror=()=>ng(q.error)}),set:(k,v)=>new Promise((ok,ng)=>{const t=d.transaction('kv','readwrite');t.objectStore('kv').put(v,k);t.oncomplete=()=>ok();t.onerror=()=>ng(t.error)})})};r.onerror=()=>rej(r.error)})}
const ls={get:async k=>{try{return JSON.parse(localStorage.getItem('kakeibo-'+k)||'null')}catch(e){return null}},set:async(k,v)=>{localStorage.setItem('kakeibo-'+k,JSON.stringify(v))}};
let chain=Promise.resolve();
function save(k){const v=JSON.parse(JSON.stringify(k==='stmts'?S.stmts:S.cfg));chain=chain.then(()=>store.set(k,v)).catch(()=>toast('保存できませんでした'));return chain}
async function putStmt(id,body){S.stmts={...S.stmts,[id]:body};await save('stmts')}
async function delStmt(id){const o={...S.stmts};delete o[id];S.stmts=o;await save('stmts');render()}
function saveCfg(){save('cfg')}
async function boot(){
 try{store=await idb()}catch(e){store=ls}
 try{S.stmts=(await store.get('stmts'))||{};const c=await store.get('cfg');if(c)S.cfg={rules:{...(c.rules||{})}}}catch(e){toast('データを読み込めませんでした')}
 S.loading=false;render();
 try{if(navigator.storage&&navigator.storage.persist){S.persist=await navigator.storage.persist();render()}}catch(e){}
 await takeShared();
}
async function takeShared(){
 if(!new URLSearchParams(location.search).has('shared')||!('caches'in self))return;
 try{const c=await caches.open('kakeibo-share'),ks=await c.keys(),fs=[];
  for(const k of ks){const r=await c.match(k);fs.push(new File([await r.blob()],decodeURIComponent(r.headers.get('x-name')||'shared.csv')));await c.delete(k)}
  history.replaceState(null,'',location.pathname);
  if(fs.length)await importFiles(fs)}catch(e){toast('共有されたファイルを読めませんでした')}
}

// ---- CSV
function parseCSV(t){const out=[];let row=[],f='',q=false;for(let i=0;i<t.length;i++){const c=t[i];if(q){if(c==='"'){if(t[i+1]==='"'){f+='"';i++}else q=false}else f+=c}else if(c==='"')q=true;else if(c===','){row.push(f);f=''}else if(c==='\n'){row.push(f);out.push(row);row=[];f=''}else if(c!=='\r')f+=c}if(f||row.length){row.push(f);out.push(row)}return out}
const ymd=s=>{const m=String(s).trim().match(/(\d{4})[\/\-.年](\d{1,2})[\/\-.月](\d{1,2})/);return m?m[1]+'-'+m[2].padStart(2,'0')+'-'+m[3].padStart(2,'0'):null};
const int=s=>{const n=parseInt(String(s).replace(/[,，円¥\s]/g,''),10);return isNaN(n)?0:n};
async function readFile(f){const buf=await f.arrayBuffer();let t;try{t=new TextDecoder('utf-8',{fatal:true}).decode(buf)}catch(e){t=new TextDecoder('shift_jis').decode(buf)}return t.replace(/^﻿/,'')}
async function importFiles(files){
 let n=0,last=null;
 for(const f of files){
  try{
   if(f.size>5*1024*1024){toast(f.name+': ファイルが大きすぎます（5MBまで）');continue}
   const g=parseCSV(await readFile(f)).filter(r=>r.some(x=>x.trim()));
   if(g.length>20000){toast(f.name+': 行が多すぎます');continue}
   const hi=g.findIndex(r=>r.some(x=>x.includes('利用日'))&&r.some(x=>x.includes('利用金額')));
   if(hi<0){toast(f.name+': PayPayカードの明細形式ではないようです');continue}
   const h=g[hi],ix=k=>h.findIndex(x=>x.includes(k));
   const iD=ix('利用日'),iS=ix('利用店名'),iA=ix('利用金額'),iM=ix('決済方法'),iJ=ix('調整額'),iP=ix('お支払日');
   const grp={};
   g.slice(hi+1).forEach(r=>{const d=ymd(r[iD]);if(!d)return;const pay=iP>=0&&ymd(r[iP])||('u'+d.slice(0,7));(grp[pay]=grp[pay]||[]).push({d,s:(r[iS]||'').trim()||'(不明)',a:int(r[iA]),m:iM>=0?(r[iM]||'').trim():'',adj:iJ>=0?int(r[iJ]):0})});
   for(const pay in grp){const id='s-'+pay;await putStmt(id,{pay,rows:grp[pay],file:f.name.slice(0,120),at:new Date().toISOString()});n+=grp[pay].length;const lm=grp[pay].map(r=>r.d.slice(0,7)).sort().pop();if(!last||lm>last)last=lm}
  }catch(e){toast(f.name+' を取り込めませんでした'+(e&&e.code==='quota_exceeded'?'（保存容量の上限）':''))}
 }
 if(n){closeMenu();S.month=last;S.year=last.slice(0,4);S.filter=null;toast(n+'件の明細を取り込みました');render()}
 $('file').value='';
}

// ---- events
$('file').addEventListener('change',e=>importFiles([...e.target.files]));
const dz=$('drop');
['dragover','dragenter'].forEach(t=>document.addEventListener(t,e=>{e.preventDefault();dz.classList.add('hot')}));
['dragleave','drop'].forEach(t=>document.addEventListener(t,e=>{e.preventDefault();if(t==='drop'||!e.relatedTarget)dz.classList.remove('hot')}));
document.addEventListener('drop',e=>{const fs=[...(e.dataTransfer&&e.dataTransfer.files||[])];if(fs.length)importFiles(fs)});
function step(dir){const ms=monthsOf(rows());if(S.period==='year'){const ys=[...new Set(ms.map(m=>m.slice(0,4)))],j=ys.indexOf(S.year)+dir;if(j<0||j>=ys.length)return;S.year=ys[j];const inY=ms.filter(m=>m.startsWith(S.year));S.month=dir<0?inY[inY.length-1]:inY[0]}else{const j=ms.indexOf(S.month)+dir;if(j<0||j>=ms.length)return;S.month=ms[j];S.year=S.month.slice(0,4)}S.shown=40;render()}
$('prev').onclick=()=>step(-1);
$('next').onclick=()=>step(1);
let lastFocus=null;
function openMenu(){lastFocus=document.activeElement;$('drawer').hidden=false;document.body.classList.add('locked');$('menuBtn').setAttribute('aria-expanded','true');$('closeBtn').focus()}
function closeMenu(){if($('drawer').hidden)return;$('drawer').hidden=true;document.body.classList.remove('locked');$('menuBtn').setAttribute('aria-expanded','false');if(lastFocus&&lastFocus.focus)lastFocus.focus()}
// ---- install
let installEvt=null;
const isIOS=/iphone|ipad|ipod/i.test(navigator.userAgent)||(navigator.platform==='MacIntel'&&navigator.maxTouchPoints>1);
const installed=()=>matchMedia('(display-mode: standalone)').matches||navigator.standalone===true;
function updateInstall(){
 const can=!installed()&&(installEvt||isIOS);
 let dismissed=false;try{dismissed=localStorage.getItem('kakeibo-install-x')==='1'}catch(e){}
 $('installBar').hidden=!can||dismissed;$('installMenu').hidden=!can;
 if(isIOS&&!installEvt){const t='Safariの共有ボタン（□に↑）から「ホーム画面に追加」を選んでください。';$('installHint').textContent=t;$('installMenuHint').textContent=t;$('installBtn').hidden=true;$('installBtn2').hidden=true}}
async function doInstall(){
 if(!installEvt)return;installEvt.prompt();
 try{const r=await installEvt.userChoice;if(r&&r.outcome==='accepted')toast('インストールしています…')}catch(e){}
 installEvt=null;updateInstall()}
addEventListener('beforeinstallprompt',e=>{e.preventDefault();installEvt=e;updateInstall()});
addEventListener('appinstalled',()=>{installEvt=null;updateInstall();toast('ホーム画面に追加しました')});
$('installBtn').onclick=doInstall;$('installBtn2').onclick=doInstall;
$('installX').onclick=()=>{try{localStorage.setItem('kakeibo-install-x','1')}catch(e){}updateInstall()};
updateInstall();
function applyTheme(t){const r=document.documentElement;if(t==='light'||t==='dark')r.dataset.theme=t;else{delete r.dataset.theme;t='auto'}
 for(const b of $('theme').children)b.setAttribute('aria-pressed',String(b.dataset.t===t));
 const metas=document.querySelectorAll('meta[name=theme-color]');metas[0].content=t==='dark'?'#1a1c21':'#ffffff';metas[1].content=t==='light'?'#ffffff':'#1a1c21';
 try{t==='auto'?localStorage.removeItem('kakeibo-theme'):localStorage.setItem('kakeibo-theme',t)}catch(e){}}
applyTheme(document.documentElement.dataset.theme||'auto');
$('theme').onclick=e=>{const b=e.target.closest('button');if(b)applyTheme(b.dataset.t)};
$('menuBtn').onclick=openMenu;$('tabMenu').onclick=openMenu;
for(const t of document.querySelectorAll('.tab[data-go]'))t.onclick=()=>{const el=$(t.dataset.go);if(t.dataset.go==='top')scrollTo({top:0,behavior:'smooth'});else if(el&&!el.closest('[hidden]'))el.scrollIntoView({behavior:'smooth',block:'start'})};
{const secs=['top','secPie','secList'],tabs=[...document.querySelectorAll('.tab[data-go]')];addEventListener('scroll',()=>{let cur='top';for(const id of secs.slice(1)){const el=$(id);if(el&&el.getBoundingClientRect().top<innerHeight*0.4)cur=id}tabs.forEach(t=>t.classList.toggle('on',t.dataset.go===cur))},{passive:true})}$('closeBtn').onclick=closeMenu;$('scrim').onclick=closeMenu;
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeMenu()});
$('wipe').onclick=async e=>{const b=e.currentTarget;if(!b.classList.contains('arm')){b.classList.add('arm');b.textContent='本当にすべて削除する';setTimeout(()=>{b.classList.remove('arm');b.textContent='すべてのデータを削除'},5000);return}
 b.classList.remove('arm');b.textContent='すべてのデータを削除';S.stmts={};S.cfg={rules:{}};S.month=null;S.year=null;S.filter=null;await save('stmts');await save('cfg');render();toast('すべてのデータを削除しました')};
$('per').onclick=e=>{const b=e.target.closest('button');if(!b||b.dataset.p===S.period)return;S.period=b.dataset.p;if(S.period==='year')S.year=S.month.slice(0,4);S.filter=null;S.shown=40;try{localStorage.setItem('kakeibo-period',S.period)}catch(err){}render()};
$('cats').onclick=e=>{const b=e.target.closest('.cat');if(!b)return;S.filter=S.filter===b.dataset.k?null:b.dataset.k;S.shown=40;render();$('list').scrollIntoView({behavior:'smooth',block:'start'})};
$('seg').onclick=e=>{const b=e.target.closest('button');if(!b||b.dataset.v===S.view)return;S.view=b.dataset.v;S.filter=null;S.shown=40;try{localStorage.setItem('kakeibo-view',S.view)}catch(err){}render()};
$('pie').onclick=e=>{const p=e.target.closest('path');if(!p)return;S.filter=S.filter===p.dataset.k?null:p.dataset.k;S.shown=40;render()};
$('trend').onclick=e=>{const b=e.target.closest('.col');if(!b||b.disabled)return;S.month=b.dataset.m;S.year=S.month.slice(0,4);if(S.period==='year'){S.period='month';try{localStorage.setItem('kakeibo-period','month')}catch(err){}}S.shown=40;render()};
$('chip').onclick=e=>{if(e.target.id==='clr'){S.filter=null;render()}};
$('q').oninput=e=>{S.q=e.target.value;S.shown=40;render()};
$('sort').onclick=e=>{const b=e.target.closest('button');if(!b||b.dataset.o===S.sort)return;S.sort=b.dataset.o;S.shown=40;try{localStorage.setItem('kakeibo-sort',S.sort)}catch(err){}render()};
$('more').onclick=()=>{S.shown+=40;render()};
$('list').addEventListener('change',e=>{const s=e.target.dataset.s;if(s==null)return;S.cfg.rules={...S.cfg.rules,[s]:e.target.value};saveCfg();render();toast('「'+s+'」を'+e.target.value+'に設定しました')});
$('stmts').onclick=async e=>{const b=e.target.closest('[data-del]');if(!b)return;if(!b.classList.contains('arm')){b.classList.add('arm');b.textContent='本当に削除';setTimeout(()=>{b.classList.remove('arm');b.textContent='削除'},4000);return}try{await delStmt(b.dataset.del);toast('削除しました')}catch(err){toast('削除できませんでした')}};

$('exp').onclick=()=>{const d=new Date(),n='kakeibo-backup-'+d.getFullYear()+String(d.getMonth()+1).padStart(2,'0')+String(d.getDate()).padStart(2,'0')+'.json';
 const b=new Blob([JSON.stringify({app:'kakeibo',v:1,at:d.toISOString(),stmts:S.stmts,cfg:S.cfg})],{type:'application/json'}),u=URL.createObjectURL(b),a=document.createElement('a');a.href=u;a.download=n;document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),2000);toast(n+' を書き出しました')};
const DRE=/^\d{4}-\d{2}-\d{2}$/;
function cleanBackup(x){
 if(!x||x.app!=='kakeibo'||!x.stmts||typeof x.stmts!=='object')return null;
 const stmts={};let n=0;
 for(const[id,t]of Object.entries(x.stmts)){
  if(!/^s-[\w-]{1,40}$/.test(id)||!t||!Array.isArray(t.rows))continue;
  const rows=[];
  for(const r of t.rows.slice(0,20000)){if(!r||!DRE.test(r.d)||typeof r.s!=='string'||!Number.isFinite(+r.a))continue;rows.push({d:r.d,s:r.s.slice(0,200),a:Math.round(+r.a),m:typeof r.m==='string'?r.m.slice(0,40):'',adj:Number.isFinite(+r.adj)?Math.round(+r.adj):0})}
  if(rows.length){stmts[id]={pay:typeof t.pay==='string'?t.pay.slice(0,20):'',rows,file:typeof t.file==='string'?t.file.slice(0,120):'',at:typeof t.at==='string'?t.at.slice(0,40):''};n+=rows.length}}
 const rules={},rr=x.cfg&&x.cfg.rules;
 if(rr&&typeof rr==='object')for(const[k,v]of Object.entries(rr))if(k!=='__proto__'&&k.length<=200&&CATS.includes(v))rules[k]=v;
 return{stmts,cfg:{rules},n}}
$('imp').addEventListener('change',async e=>{const f=e.target.files[0];e.target.value='';if(!f)return;
 try{if(f.size>20*1024*1024)throw 0;const x=cleanBackup(JSON.parse(await f.text()));if(!x||!x.n)throw 0;
  const n=x.n;
  pendingRestore=x;$('impl').hidden=true;$('rst').hidden=false;$('rst').textContent=n+'件で置き換える';setTimeout(()=>{pendingRestore=null;$('rst').hidden=true;$('impl').hidden=false},8000)}
 catch(err){toast('この家計簿のバックアップファイルではないようです')}});
let pendingRestore=null;
{const b=document.createElement('button');b.className='btn del arm';b.id='rst';b.hidden=true;$('impl').after(b);
 b.onclick=async()=>{const x=pendingRestore;if(!x)return;pendingRestore=null;b.hidden=true;$('impl').hidden=false;S.stmts=x.stmts;S.cfg={rules:{...x.cfg.rules}};S.month=null;S.year=null;await save('stmts');await save('cfg');render();toast('復元しました')}}
// ---- updates: the app runs from the copy saved on this phone; a new version is swapped in only when the user presses 更新する
function swAsk(msg){const c=navigator.serviceWorker&&navigator.serviceWorker.controller;if(!c)return Promise.resolve(null);
 return new Promise(res=>{const ch=new MessageChannel();const t=setTimeout(()=>res(null),3000);ch.port1.onmessage=e=>{clearTimeout(t);res(e.data)};c.postMessage(msg,[ch.port2])})}
let updDismissed=false;
async function refreshUpdate(){
 const st=await swAsk({type:'STATUS'});
 const has=!!(st&&st.latest&&st.current&&st.latest!==st.current);
 $('updBar').hidden=!has||updDismissed;$('updBtn2').hidden=!has;
 $('updStatus').textContent=st?(has?'新しいバージョン（'+st.latest+'）があります。いまの版：'+st.current:'最新の版を使っています（'+st.current+'）'):'いまの版：'+APP_VERSION;
 return has}
async function applyUpdate(){const r=await swAsk({type:'APPLY'});if(r&&r.ok)location.reload();else toast('更新できませんでした。少し待ってからもう一度お試しください')}
async function checkUpdate(){
 if(!swReg){toast('この環境では更新を確認できません');return}
 $('updStatus').textContent='確認しています…';
 try{await swReg.update()}catch(e){}
 const w=swReg.installing||swReg.waiting;
 if(w&&w.state!=='activated')await new Promise(r=>{const t=setTimeout(r,15000);navigator.serviceWorker.addEventListener('controllerchange',()=>{clearTimeout(t);r()},{once:true})});
 if(!await refreshUpdate())toast('最新の版です')}
let swReg=null;
if('serviceWorker'in navigator){
 navigator.serviceWorker.register('sw.js',{updateViaCache:'none'}).then(r=>{swReg=r;refreshUpdate()}).catch(()=>{});
 navigator.serviceWorker.addEventListener('controllerchange',()=>refreshUpdate());
}
$('updBtn').onclick=applyUpdate;$('updBtn2').onclick=applyUpdate;$('updCheck').onclick=checkUpdate;
$('updX').onclick=()=>{updDismissed=true;$('updBar').hidden=true};
$('updStatus').textContent='いまの版：'+APP_VERSION;
render();boot();
}
