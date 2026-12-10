import React, { useState } from 'react';
import { Check, Copy, Play } from 'lucide-react';

export const ApiReferenceView: React.FC = () => {
  const [selectedEndpoint, setSelectedEndpoint] = useState<'translate' | 'info' | 'corpus'>('translate');
  const [testSentence, setTestSentence] = useState('The student reads the blue book in the library.');
  const [scoringMode, setScoringMode] = useState<'bahdanau' | 'luong'>('bahdanau');
  const [temperature, setTemperature] = useState(1.0);
  const [responseText, setResponseText] = useState<string | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [statusCode, setStatusCode] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);
  const [copied, setCopied] = useState(false);

  const origin = typeof window !== 'undefined' ? window.location.origin : 'http://localhost:3000';

  const curlSnippet =
    selectedEndpoint === 'translate'
      ? `curl -X POST ${origin}/api/translate \\
  -H "Content-Type: application/json" \\
  -d '${JSON.stringify({ sentence: testSentence, scoringMode, temperature })}'`
      : selectedEndpoint === 'info'
      ? `curl ${origin}/api/model/info`
      : `curl "${origin}/api/corpus?split=val&limit=5"`;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(curlSnippet);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard unavailable in restricted frame
    }
  };

  const handleRunTest = async () => {
    setLoading(true);
    const t0 = performance.now();
    try {
      let res: Response;
      if (selectedEndpoint === 'translate') {
        res = await fetch('/api/translate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ sentence: testSentence, scoringMode, temperature }),
        });
      } else if (selectedEndpoint === 'info') {
        res = await fetch('/api/model/info');
      } else {
        res = await fetch('/api/corpus?split=val&limit=5');
      }
      const data = await res.json();
      setStatusCode(res.status);
      setLatencyMs(Number((performance.now() - t0).toFixed(1)));
      setResponseText(JSON.stringify(data, null, 2));
    } catch (err) {
      setStatusCode(500);
      setResponseText(JSON.stringify({ error: String(err) }, null, 2));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-8">
      <div className="border-b border-slate-200 pb-5">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
          Lightweight Inference API
        </h1>
        <p className="mt-1 text-sm text-slate-600">
          The trained 2-layer Bi-GRU Seq2Seq model and 12,500-pair corpus are served via Express JSON endpoints on this host.
        </p>
      </div>

      {/* Endpoint Directory Table */}
      <div className="border border-slate-200 bg-white overflow-x-auto">
        <table className="w-full border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
              <th className="py-3 pl-5 pr-3 font-medium">Method</th>
              <th className="px-3 py-3 font-medium">Endpoint</th>
              <th className="px-3 py-3 font-medium">Description</th>
              <th className="py-3 pl-3 pr-5 font-medium">Payload / Query</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            <tr>
              <td className="py-3 pl-5 pr-3 font-mono font-semibold text-[#2563EB]">POST</td>
              <td className="px-3 py-3 font-mono text-slate-900">/api/translate</td>
              <td className="px-3 py-3 text-slate-600">
                Runs beam search translation and returns the full 4D attention tensor [2][4][T][S], energies, and top-5 probabilities.
              </td>
              <td className="py-3 pl-3 pr-5 font-mono text-slate-500">
                {`{ sentence, scoringMode, temperature }`}
              </td>
            </tr>
            <tr>
              <td className="py-3 pl-5 pr-3 font-mono font-semibold text-emerald-700">GET</td>
              <td className="px-3 py-3 font-mono text-slate-900">/api/model/info</td>
              <td className="px-3 py-3 text-slate-600">
                Returns model hyperparameters, parameter count, head descriptions, and 12-epoch training history.
              </td>
              <td className="py-3 pl-3 pr-5 font-mono text-slate-500">—</td>
            </tr>
            <tr>
              <td className="py-3 pl-5 pr-3 font-mono font-semibold text-emerald-700">GET</td>
              <td className="px-3 py-3 font-mono text-slate-900">/api/corpus</td>
              <td className="px-3 py-3 text-slate-600">
                Searches and paginates the 12,500-pair English–French parallel corpus by split and grammatical category.
              </td>
              <td className="py-3 pl-3 pr-5 font-mono text-slate-500">
                ?q=&amp;split=train|val|test&amp;page=1&amp;limit=20
              </td>
            </tr>
            <tr>
              <td className="py-3 pl-5 pr-3 font-mono font-semibold text-[#2563EB]">POST</td>
              <td className="px-3 py-3 font-mono text-slate-900">/api/model/finetune</td>
              <td className="px-3 py-3 text-slate-600">
                Performs online SGD gradient updates on a supplied (English, French) sentence pair.
              </td>
              <td className="py-3 pl-3 pr-5 font-mono text-slate-500">
                {`{ source, target, steps }`}
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      {/* Live Interactive API Console */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="flex flex-col gap-4 border border-slate-200 bg-white p-5">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">Live Request Builder</h2>
            <div className="flex items-center border border-slate-200 bg-slate-50 p-0.5">
              {([
                ['translate', 'POST /translate'],
                ['info', 'GET /info'],
                ['corpus', 'GET /corpus'],
              ] as const).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setSelectedEndpoint(key)}
                  className={`px-2.5 py-1 font-mono text-[11px] font-medium transition-colors whitespace-nowrap ${
                    selectedEndpoint === key
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          {selectedEndpoint === 'translate' && (
            <div className="space-y-3">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">
                  sentence
                </label>
                <input
                  type="text"
                  value={testSentence}
                  onChange={(e) => setTestSentence(e.target.value)}
                  className="h-9 w-full border border-slate-200 bg-slate-50 px-3 text-xs text-slate-900 focus:border-[#2563EB] focus:bg-white focus:outline-none"
                />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-700">
                    scoringMode
                  </label>
                  <select
                    value={scoringMode}
                    onChange={(e) => setScoringMode(e.target.value as 'bahdanau' | 'luong')}
                    className="h-9 w-full border border-slate-200 bg-white px-2.5 text-xs text-slate-900 focus:border-[#2563EB] focus:outline-none"
                  >
                    <option value="bahdanau">bahdanau</option>
                    <option value="luong">luong</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-700">
                    temperature ({temperature.toFixed(2)})
                  </label>
                  <input
                    type="range"
                    min={0.4}
                    max={2.0}
                    step={0.1}
                    value={temperature}
                    onChange={(e) => setTemperature(Number(e.target.value))}
                    className="h-9 w-full cursor-pointer accent-[#2563EB]"
                  />
                </div>
              </div>
            </div>
          )}

          {/* cURL Snippet */}
          <div>
            <div className="mb-1.5 flex items-center justify-between text-xs text-slate-500">
              <span>cURL Request</span>
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1 text-slate-600 hover:text-slate-900"
              >
                {copied ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}
                <span>{copied ? 'Copied' : 'Copy'}</span>
              </button>
            </div>
            <pre className="overflow-x-auto border border-slate-200 bg-slate-950 p-3.5 font-mono text-[11px] leading-relaxed text-slate-100">
              {curlSnippet}
            </pre>
          </div>

          <button
            type="button"
            onClick={handleRunTest}
            disabled={loading}
            className="inline-flex h-10 items-center justify-center gap-2 bg-[#2563EB] px-4 text-xs font-medium text-white hover:bg-[#1D4ED8] disabled:opacity-50 transition-colors"
          >
            <Play className="h-3.5 w-3.5" />
            <span>{loading ? 'Sending Request…' : 'Send Live Request'}</span>
          </button>
        </div>

        {/* JSON Response Output */}
        <div className="flex flex-col border border-slate-200 bg-white p-5">
          <div className="mb-3 flex items-center justify-between text-xs">
            <h2 className="text-sm font-semibold text-slate-900">JSON Response</h2>
            {statusCode !== null && (
              <span className="font-mono tabular-nums text-slate-600">
                HTTP {statusCode} · {latencyMs} ms
              </span>
            )}
          </div>
          <pre className="max-h-[380px] flex-1 overflow-auto border border-slate-200 bg-slate-50 p-3.5 font-mono text-[11px] leading-relaxed text-slate-800">
            {responseText ?? 'Click "Send Live Request" to inspect the live JSON payload.'}
          </pre>
        </div>
      </div>
    </div>
  );
};
