import { useState } from 'react'

function App() {
const [file, setFile] = useState(null)
const [question, setQuestion] = useState('')
const [answer, setAnswer] = useState('')
const [loading, setLoading] = useState(false)

function handleAsk() {
if (!file) {
setAnswer('Upload a PDF first.')
return
}
if (!question.trim()) {
setAnswer('Type a question first.')
return
}
setLoading(true)
fetch('/api/ask/', {
method: 'POST',
headers: { 'Content-Type': 'application/json' },
body: JSON.stringify({ question: question }),
})
.then((response) => response.json())
.then((data) => setAnswer(data.answer || data.error || 'No answer.'))
.catch(() => setAnswer('Could not reach the backend.'))
.finally(() => setLoading(false))
}

return (
<div style={{ maxWidth: 640, margin: '48px auto', fontFamily: 'system-ui, sans-serif', padding: '0 16px' }}>
<h1 style={{ marginBottom: 4 }}>Ask your PDF</h1>
<p style={{ color: '#666', marginTop: 0 }}>Answers come only from the document you upload.</p>

<input
type="file"
accept=".pdf"
onChange={(e) => setFile(e.target.files[0])}
style={{ marginTop: 16 }}
/>

<div style={{ marginTop: 16 }}>
<input
type="text"
value={question}
onChange={(e) => setQuestion(e.target.value)}
placeholder="Ask something about the document"
style={{ width: '100%', padding: 10, fontSize: 15, boxSizing: 'border-box' }}
/>
</div>

<button
onClick={handleAsk}
disabled={loading}
style={{ marginTop: 12, padding: '10px 20px', fontSize: 15, cursor: 'pointer' }}
>
{loading ? 'Thinking...' : 'Ask'}
</button>

{answer && (
<div style={{ marginTop: 24, padding: 16, background: '#f4f4f4', borderRadius: 8, lineHeight: 1.5 }}>
{answer}
</div>
)}
</div>
)
}

export default App
