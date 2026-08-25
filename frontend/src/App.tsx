/**
 * The shell: a sidebar and three pages, routed on the URL hash.
 */

import { useCallback, useEffect, useState } from 'react'
import { api, type Conversation, type Stats, type StoredMessage } from './api'
import { Chat } from './pages/Chat'
import { Graph } from './pages/Graph'
import { Vault } from './pages/Vault'
import { Menu, Plus, Stock, Trash } from './components/marks'

type Route = 'chat' | 'knowledge' | 'graph'
const ROUTES: { id: Route; label: string }[] = [
  { id: 'chat', label: 'Chat' },
  { id: 'knowledge', label: 'Knowledge base' },
  { id: 'graph', label: 'Graph' },
]

function currentRoute(): Route {
  const hash = window.location.hash.replace(/^#\/?/, '')
  return ROUTES.find((r) => r.id === hash)?.id ?? 'chat'
}

const STOCK_KEY = 'siglum.stock'

export default function App() {
  const [route, setRoute] = useState<Route>(currentRoute)
  const [stock, setStock] = useState<'bone' | 'night'>(() => {
    try {
      return localStorage.getItem(STOCK_KEY) === 'night' ? 'night' : 'bone'
    } catch {
      return 'bone'
    }
  })

  const [stats, setStats] = useState<Stats | null>(null)
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [conversationId, setConversationId] = useState(() => `c${Date.now()}`)
  const [stored, setStored] = useState<StoredMessage[] | null>(null)
  const [navOpen, setNavOpen] = useState(false)
  const [offline, setOffline] = useState(false)

  useEffect(() => {
    document.documentElement.dataset.stock = stock
    try { localStorage.setItem(STOCK_KEY, stock) } catch { /* private window */ }
  }, [stock])

  useEffect(() => {
    const onHash = () => { setRoute(currentRoute()); setNavOpen(false) }
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  const refresh = useCallback(async () => {
    try {
      const [nextStats, list] = await Promise.all([api.stats(), api.conversations()])
      setStats(nextStats)
      setConversations(list.conversations)
      setOffline(false)
    } catch {
      setOffline(true)
    }
  }, [])

  useEffect(() => { void refresh() }, [refresh])

  const newThread = () => {
    setConversationId(`c${Date.now()}`)
    setStored(null)
    window.location.hash = '#/chat'
  }

  const openThread = async (id: string) => {
    setConversationId(id)
    window.location.hash = '#/chat'
    setStored(await api.conversation(id).then((r) => r.messages).catch(() => []))
  }

  const removeThread = async (id: string, event: React.MouseEvent) => {
    event.stopPropagation()
    await api.deleteConversation(id).catch(() => undefined)
    if (id === conversationId) newThread()
    void refresh()
  }

  return (
    <div className="shell">
      {navOpen && <div className="scrim" onClick={() => setNavOpen(false)} />}

      <nav className={`sidebar${navOpen ? ' is-open' : ''}`} aria-label="Main">
        <div className="side__top">
          <span className="side__brand">Siglum</span>
          <button
            className="btn btn--bare"
            style={{ marginLeft: 'auto' }}
            onClick={() => setStock(stock === 'bone' ? 'night' : 'bone')}
            aria-label={`Switch to ${stock === 'bone' ? 'dark' : 'light'} theme`}
          >
            <Stock size={14} />
          </button>
        </div>

        <div className="side__nav">
          <button className="side__link" onClick={newThread}>
            <Plus size={13} /> New chat
          </button>
          {ROUTES.map((entry) => (
            <a
              key={entry.id}
              className="side__link"
              href={`#/${entry.id}`}
              aria-current={route === entry.id ? 'page' : undefined}
            >
              {entry.label}
            </a>
          ))}
        </div>

        <div className="side__head">Recent</div>
        <div className="side__threads">
          {conversations.length === 0 && (
            <p className="side__link" style={{ cursor: 'default' }}>Nothing asked yet</p>
          )}
          {conversations.map((conversation) => (
            <button
              key={conversation.id}
              className="thread"
              aria-current={conversation.id === conversationId}
              onClick={() => void openThread(conversation.id)}
            >
              <span className="thread__title">{conversation.title || 'Untitled'}</span>
              <span
                role="button"
                tabIndex={0}
                className="thread__del"
                aria-label={`Delete ${conversation.title}`}
                onClick={(event) => void removeThread(conversation.id, event)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter') void removeThread(conversation.id, event as never)
                }}
              >
                <Trash size={12} />
              </span>
            </button>
          ))}
        </div>

        <div className="side__foot">
          <div className="side__stat"><span>Documents</span><span>{stats?.documents.documents ?? 0}</span></div>
          <div className="side__stat"><span>Entities</span><span>{stats?.graph.nodes ?? 0}</span></div>
          {offline && <p style={{ color: '#d1544a', margin: '8px 0 0' }}>Backend unreachable</p>}
        </div>
      </nav>

      <main className="main">
        <div className="topbar">
          <button className="btn btn--bare nav-toggle" onClick={() => setNavOpen(true)} aria-label="Open navigation">
            <Menu size={16} />
          </button>
          <span>{ROUTES.find((r) => r.id === route)?.label}</span>
          {stats && <span className="topbar__note">{stats.llm.model}</span>}
        </div>

        {route === 'chat' && (
          <Chat
            conversationId={conversationId}
            stored={stored}
            onExchangeCommitted={refresh}
            vaultEmpty={(stats?.documents.documents ?? 0) === 0}
            llmConfigured={Boolean(stats?.llm.configured)}
          />
        )}
        {route === 'graph' && <Graph graphEmpty={(stats?.graph.nodes ?? 0) === 0} />}
        {route === 'knowledge' && <Vault stats={stats} onChanged={refresh} />}
      </main>
    </div>
  )
}
