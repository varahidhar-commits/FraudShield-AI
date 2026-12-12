const fs=require('fs'),assert=require('assert');
let elements={};global.document={getElementById:id=>elements[id]??={value:id==='cut'?98:0,get valueAsNumber(){return +this.value}},querySelectorAll:()=>[]};
const js=[...fs.readFileSync('FraudShield.html','utf8').matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]).join('\n');
eval(js+`
for(const r of data.examples){
 const {phi,bias}=explain(r.x);
 assert(Math.abs(1/(1+Math.exp(-phi.reduce((a,b)=>a+b,bias)))-r.p)<1e-5);
}
assert(data.n===56746 && data.stats.length===99)
assert(batch([data.names,...data.examples.map(r=>r.x)].join('\\n')).length===data.examples.length)
assert.throws(()=>batch('invalid'))
$('reset').onclick();assert(current().t===.5);$('next').onclick();$('chosen').onclick();assert(current().t===.98);
console.log('Passed',data.examples.length,'explanations, CSV scoring, validation, threshold toggles');
`)
