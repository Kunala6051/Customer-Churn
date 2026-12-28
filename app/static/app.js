"use strict";
const {sample, categories} = JSON.parse(document.getElementById("initial-data").textContent);
const $ = id => document.getElementById(id);
const groups = [
  ["Customer information", [["gender","Gender"],["SeniorCitizen","Senior citizen"],["Partner","Partner"],["Dependents","Dependents"]]],
  ["Account & billing", [["tenure","Tenure (months)"],["Contract","Contract"],["MonthlyCharges","Monthly charges"],["TotalCharges","Total charges"],["PaperlessBilling","Paperless billing"],["PaymentMethod","Payment method"]]],
  ["Products & services", [["PhoneService","Phone service"],["MultipleLines","Multiple lines"],["InternetService","Internet service"],["OnlineSecurity","Online security"],["OnlineBackup","Online backup"],["DeviceProtection","Device protection"],["TechSupport","Technical support"],["StreamingTV","Streaming TV"],["StreamingMovies","Streaming movies"]]]
];
const fields = {};
for (const [name, list] of groups) {
  const fieldset = document.createElement("fieldset"); fieldset.className = "field-group";
  const legend = document.createElement("legend"); legend.textContent = name; fieldset.append(legend);
  const grid = document.createElement("div"); grid.className = "field-grid";
  for (const [key, label] of list) {
    const wrap = document.createElement("div"); wrap.className = "field";
    const title = document.createElement("label"); title.htmlFor = key; title.textContent = label;
    const options = key === "SeniorCitizen" ? [0,1] : categories[key];
    let input;
    if (options) {
      input = document.createElement("select");
      for (const value of options) {
        const option = document.createElement("option"); option.value = value;
        option.textContent = key === "SeniorCitizen" ? (value === 1 ? "Yes" : "No") : value;
        input.append(option);
      }
    } else {
      input = document.createElement("input"); input.type = "number"; input.min = "0";
      input.step = key === "tenure" ? "1" : "any"; input.required = key !== "TotalCharges";
    }
    input.id = key; input.name = key; fields[key] = input; wrap.append(title,input); grid.append(wrap);
  }
  fieldset.append(grid); $("fields").append(fieldset);
}
const addons = ["OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"];
function syncServices(){
  const offline=fields.InternetService.value==="No";
  for(const k of addons){
    fields[k].disabled=offline;
    if(offline) fields[k].value="No internet service";
    else if(fields[k].value==="No internet service") fields[k].value="No";
  }
  const phone=fields.PhoneService.value==="No";
  fields.MultipleLines.disabled=phone;
  if(phone) fields.MultipleLines.value="No phone service";
  else if(fields.MultipleLines.value==="No phone service") fields.MultipleLines.value="No";
}
let revision = 0;
function resetResult(){
  revision++;
  $("gauge").style.setProperty("--progress", "0%");
  $("probability").textContent="—";
  $("risk-tag").className="risk-tag";
  $("risk-tag").textContent="Awaiting input";
  $("prediction").textContent="—";
  $("risk-bar").style.width="0%";
  $("result-description").textContent="Complete the profile and run a prediction to see the model’s estimate.";
}
function loadSample(){
  for(const [key,input] of Object.entries(fields)) input.value=sample[key];
  syncServices(); resetResult(); $("predict-error").hidden=true;
}
loadSample();
$("sample").addEventListener("click",loadSample);
for(const el of Object.values(fields)) el.addEventListener("input",()=>{syncServices();resetResult();});
for(const button of document.querySelectorAll(".nav")){
  button.addEventListener("click",()=>{
    for(const b of document.querySelectorAll(".nav")) {b.classList.toggle("active",b===button); b.setAttribute("aria-current",b===button?"page":"false");}
    for(const v of document.querySelectorAll(".view")) v.hidden=v.id!==button.dataset.view;
    $("page-title").textContent=button.textContent.trim().replace(/^[◎▤◈]\s*/,"");
  });
}
async function call(url,options={}){
  const response=await fetch(url,options);
  let body;try{body=await response.json()}catch{throw Error("The server returned an unreadable response.")}
  if(!response.ok)throw Error(body.error||"Request failed.");
  return body;
}
call("/health").then(()=>{$("health").textContent="API online";$("health-dot").className="online";}).catch(()=>{$("health").textContent="API unavailable";$("health-dot").className="offline";});
$("customer-form").addEventListener("submit",async event=>{
  event.preventDefault();const button=$("predict-btn");button.disabled=true;button.textContent="Scoring…";$("predict-error").hidden=true;
  // Disabled service fields still belong in the API feature contract.
  const requestRevision=revision;
  const customer=Object.fromEntries(Object.entries(fields).map(([key,el])=>[key,el.type==="number"||key==="SeniorCitizen"?(el.value===""?null:Number(el.value)):el.value]));
  try{
    const result=await call("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({customer})});
    if(requestRevision!==revision)return;
    const p=result.churn_probability*100,high=result.churn_prediction==="Yes",color=high?"#d45f50":"#16847d";
    $("probability").textContent=p.toFixed(1)+"%";
    $("gauge").style.setProperty("--progress",p+"%");$("gauge").style.setProperty("--gauge-color",color);
    $("risk-bar").style.width=p+"%";$("risk-bar").style.background=color;
    $("risk-tag").textContent=high?"Higher risk":"Lower risk";$("risk-tag").className="risk-tag "+(high?"high":"low");
    $("prediction").textContent=result.churn_prediction;
    $("result-description").textContent=high?"The estimated churn probability reaches the decision threshold. Consider a retention review.":"The estimate is below the decision threshold. Continue monitoring customer satisfaction.";
  }catch(e){if(requestRevision===revision){resetResult();$("predict-error").textContent=e.message;$("predict-error").hidden=false;}}
  finally{button.disabled=false;button.textContent="Estimate churn risk →";}
});
let batchRows=[];
$("csv-file").addEventListener("change",()=>{$("file-label").textContent=$("csv-file").files[0]?.name||"Choose a CSV file";$("batch-results").hidden=true;});
$("batch-form").addEventListener("submit",async event=>{
  event.preventDefault();const button=$("batch-btn");button.disabled=true;button.textContent="Scoring customers…";$("batch-error").hidden=true;$("batch-results").hidden=true;
  try{
    const result=await call("/api/batch",{method:"POST",body:new FormData(event.target)});
    batchRows=result.rows;const s=result.summary;const stats=$("batch-stats");stats.replaceChildren();
    for(const [label,value] of [["Customers",s.total],["At risk",s.at_risk],["Failed rows",s.failed],["Mean probability",s.average_probability===null?"—":(s.average_probability*100).toFixed(1)+"%"]]){
      const card=document.createElement("article");card.className="panel stat";const name=document.createElement("span");name.textContent=label;const data=document.createElement("strong");data.textContent=value;card.append(name,data);stats.append(card);
    }
    $("batch-note").textContent=s.successful+" successful predictions · "+s.failed+" rows with errors";
    const tbody=$("results-body");tbody.replaceChildren();
    for(const row of batchRows){
      const tr=document.createElement("tr");
      [row.customerID,row.churn_probability===null?"—":(row.churn_probability*100).toFixed(1)+"%",row.churn_prediction||"—",row.error||"Scored"].forEach((v,i)=>{const td=document.createElement("td");td.textContent=v;if(i===2)td.className=v==="Yes"?"table-risk":v==="No"?"table-ok":"";tr.append(td);});tbody.append(tr);
    }
    $("batch-results").hidden=false;
  }catch(e){$("batch-error").textContent=e.message;$("batch-error").hidden=false;}
  finally{button.disabled=false;button.textContent="Run batch scoring →";}
});
function csvCell(value){
  let text=value===null?"":String(value);
  // Prevent formula execution when users open the exported CSV in a spreadsheet.
  if(/^[=+\-@\t\r]/.test(text))text="'"+text;
  return '"'+text.replace(/"/g,'""')+'"';
}
$("download-results").addEventListener("click",()=>{
  const keys=["customerID","churn_probability","churn_prediction","error"];
  const csv=[keys.join(","),...batchRows.map(row=>keys.map(k=>csvCell(row[k])).join(","))].join("\r\n");
  const url=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));const a=document.createElement("a");a.href=url;a.download="churnsignal-scored.csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
