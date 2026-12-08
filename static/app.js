const $ = id => document.getElementById(id);
let current = null;
let version = 0;
function invalidate() {
  version += 1;
  current = null;
  $('output').value = '';
  $('copy').disabled = $('report').disabled = true;
  $('details').textContent = $('status').textContent = '';
}
$('source').onchange = () => {
  if ($('source').value !== 'eng_Latn') $('target').value = 'eng_Latn';
  else if ($('target').value === 'eng_Latn') $('target').value = 'bcl_South';
  invalidate();
};
$('target').onchange = () => {
  if ($('target').value !== 'eng_Latn') $('source').value = 'eng_Latn';
  else if ($('source').value === 'eng_Latn') $('source').value = 'bcl_South';
  invalidate();
};
$('input').oninput = invalidate;
async function post(path, data) {
  const response = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)});
  const result = await response.json();
  if (!response.ok) throw Error(typeof result.detail === 'string' ? result.detail : 'Check the sentence and language choices.');
  return result;
}
$('translate').onclick = async () => {
  if (!$('input').value.trim()) { $('status').textContent = 'Enter a sentence first.'; return; }
  invalidate();
  const requestVersion = version;
  const payload = {source_text: $('input').value, source_lang: $('source').value, target_lang: $('target').value};
  $('translate').disabled = true;
  $('status').textContent = 'Translating… The first request may take longer while the model loads.';
  try {
    const result = await post('/api/v1/translate', payload);
    // An edit during inference makes this response belong to an older sentence.
    if (requestVersion !== version) return;
    current = result;
    $('output').value = result.translated_text;
    $('copy').disabled = $('report').disabled = false;
    $('status').textContent = 'Translation complete.';
    const details = [];
    if (Number.isFinite(result.inference_latency_ms)) details.push(Math.round(result.inference_latency_ms) + ' ms');
    if (Number.isFinite(result.source_tokens)) details.push(result.source_tokens + ' input tokens');
    if (Number.isFinite(result.confidence_score)) details.push('Model score: ' + (100 * result.confidence_score).toFixed(1) + '% (not accuracy)');
    $('details').textContent = details.join(' · ');
  } catch (error) {
    if (requestVersion === version) $('status').textContent = error.message;
  } finally { $('translate').disabled = false; }
};
$('copy').onclick = async () => {
  try { await navigator.clipboard.writeText($('output').value); $('status').textContent = 'Translation copied.'; }
  catch { $('status').textContent = 'Select the translation and copy it manually.'; }
};
$('report').onclick = () => {
  if (!current) return;
  $('suggestion').value = $('comment').value = '';
  $('category').value = 'meaning';
  $('feedback').showModal();
};
$('cancel').onclick = () => $('feedback').close();
$('send').onclick = async () => {
  if (!current) return;
  try {
    $('send').disabled = true;
    await post('/api/v1/feedback', {translation_id: current.translation_id, category: $('category').value,
      comment: $('comment').value, suggested_translation: $('suggestion').value});
    $('feedback').close(); $('status').textContent = 'Thank you. Your report was saved.';
  } catch (error) { $('status').textContent = error.message; }
  finally { $('send').disabled = false; }
};
