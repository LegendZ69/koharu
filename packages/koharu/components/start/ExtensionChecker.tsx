'use client'

import { openUrl } from '@tauri-apps/plugin-opener'
import {
  AlertTriangle,
  ArrowUpCircle,
  Check,
  ChevronDown,
  ChevronRight,
  Download,
  ExternalLink,
  GitCommitHorizontal,
  GitFork,
  History,
  Layers,
  LoaderCircle,
  PackageCheck,
  PackageX,
  RefreshCw,
  Search,
  Sparkles,
  Star,
  Trash2,
} from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { create } from 'zustand'

import {
  commands,
  type CheckerHistorySnapshot,
  type CuratedMirrorLink,
  type CuratedSiteCheckResult,
  type CuratedSourceId,
  type ExtensionCheckerReport,
  type ExtensionUpstreamCommit,
  type MatchedExtensionRecord,
  type RemovedExtensionRecord,
} from '@koharu/ipc/protocol'
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@koharu/ui/components/alert-dialog'
import { Badge } from '@koharu/ui/components/badge'
import { Button } from '@koharu/ui/components/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@koharu/ui/components/dialog'
import { Input } from '@koharu/ui/components/input'
import { ScrollArea } from '@koharu/ui/components/scroll-area'
import { cn } from '@koharu/ui/lib/utils'

type CheckerTab =
  | 'updates'
  | 'missing'
  | 'removed'
  | 'mirrors'
  | 'unlisted'
  | 'builtin'
  | 'all'
  | 'history'

type SourceFilter = 'all' | CuratedSourceId

const CURATED_SOURCES: Array<{ id: CuratedSourceId; label: string; short: string; url: string }> = [
  {
    id: 'everythingMoeMangaRaws',
    label: 'EverythingMoe Manga (Raws)',
    short: 'EM Manga Raws',
    url: 'https://everythingmoe.com/section/manga?filter=Raws',
  },
  {
    id: 'everythingMoeManhwaRaws',
    label: 'EverythingMoe Manhwa (Raws)',
    short: 'EM Manhwa Raws',
    url: 'https://everythingmoe.com/section/manhwa?filter=Raws',
  },
  {
    id: 'fmhyMangaStars',
    label: 'FMHY Manga (★ Stars)',
    short: 'FMHY ★ Manga',
    url: 'https://fmhy.pages.dev/reading#manga',
  },
  {
    id: 'fmhyNonEnglishManga',
    label: 'FMHY Non-English (Chinese Manga)',
    short: 'FMHY ZH Manga',
    url: 'https://fmhy.pages.dev/non-english#manga',
  },
  {
    id: 'fmhyNonEnglishJapaneseReading',
    label: 'FMHY Non-English (JP Reading / 読書)',
    short: 'FMHY JP 読書',
    url: 'https://fmhy.pages.dev/non-english#reading-%E8%AA%AD%E6%9B%B8',
  },
  {
    id: 'clarasGuideRawMangaz',
    label: "Clara's Guide (Raw Manga)",
    short: "Clara's Raws",
    url: 'https://clarasguide.valeena.workers.dev/Guides/rawmangaz/',
  },
  {
    id: 'wotakuManga',
    label: 'Wotaku Wiki (Manga)',
    short: 'Wotaku Manga',
    url: 'https://wotaku.wiki/websites#manga',
  },
  {
    id: 'justIndexManga',
    label: 'JustIndex (Manga)',
    short: 'JustIndex',
    url: 'https://justindex.cc/section/manga',
  },
]

function sourceShortLabel(id: CuratedSourceId | null | undefined): string {
  return CURATED_SOURCES.find((s) => s.id === id)?.short ?? 'Curated'
}

function hostOf(rawUrl: string | null | undefined): string {
  if (!rawUrl) return ''
  try {
    return new URL(rawUrl).hostname.replace(/^www\./, '')
  } catch {
    return rawUrl
  }
}

function formatTimestamp(iso: string | null | undefined): string {
  if (!iso) return ''
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  })
}

function displayVersion(ext: MatchedExtensionRecord): string {
  if (ext.isInstalled && ext.installedVersion) {
    if (ext.hasUpdate && ext.latestVersion) {
      return `v${ext.installedVersion} → v${ext.latestVersion}`
    }
    return ext.isBuiltinKoharu ? ext.installedVersion : `v${ext.installedVersion}`
  }
  if (ext.latestVersion) return `v${ext.latestVersion}`
  return 'Unknown'
}

interface ExtensionCheckerStore {
  dialogOpen: boolean
  report: ExtensionCheckerReport | null
  history: CheckerHistorySnapshot[]
  checking: boolean
  error: string | null
  actionBanner: string | null
  pendingExternalSync: boolean
  queuedRecheck: boolean
  upstreamCommits: ExtensionUpstreamCommit[]
  loadingUpstream: boolean
  fmhyDiffs: Record<string, string>
  loadingDiffs: Record<string, boolean>
}

export const useExtensionChecker = create<ExtensionCheckerStore>()(() => ({
  dialogOpen: false,
  report: null,
  history: [],
  checking: false,
  error: null,
  actionBanner: null,
  pendingExternalSync: false,
  queuedRecheck: false,
  upstreamCommits: [],
  loadingUpstream: false,
  fmhyDiffs: {},
  loadingDiffs: {},
}))

export function openExtensionChecker(): void {
  useExtensionChecker.setState({ dialogOpen: true })
  const state = useExtensionChecker.getState()
  if (!state.checking && (!state.report || state.pendingExternalSync)) {
    void runExtensionCheck()
  }
}

export function handleAnymexExtensionsChanged(): void {
  const state = useExtensionChecker.getState()
  if (!state.dialogOpen && !state.report) return
  if (state.checking) {
    useExtensionChecker.setState({ queuedRecheck: true })
    return
  }
  void runExtensionCheck()
}

export async function loadCachedExtensionHistory(): Promise<void> {
  try {
    const history = await commands.getExtensionCheckerHistory()
    useExtensionChecker.setState({ history })
  } catch {
    // Ignore initial cache read error
  }
}

export async function runExtensionCheck(): Promise<ExtensionCheckerReport | null> {
  if (useExtensionChecker.getState().checking) {
    useExtensionChecker.setState({ queuedRecheck: true })
    return useExtensionChecker.getState().report
  }
  useExtensionChecker.setState({ checking: true, error: null, queuedRecheck: false })
  try {
    const state = await commands.checkExtensions()
    const shouldClearBanner = useExtensionChecker.getState().pendingExternalSync
    useExtensionChecker.setState({
      report: state.report,
      history: state.history,
      checking: false,
      error: null,
      pendingExternalSync: false,
      ...(shouldClearBanner ? { actionBanner: null } : {}),
    })
    if (useExtensionChecker.getState().queuedRecheck) {
      void runExtensionCheck()
    }
    return state.report
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err)
    useExtensionChecker.setState({ checking: false, error: message })
    return null
  }
}

export async function loadExtensionUpstreamCommits(force = false): Promise<void> {
  const state = useExtensionChecker.getState()
  if (state.loadingUpstream) return
  if (!force && state.upstreamCommits.length > 0) return
  useExtensionChecker.setState({ loadingUpstream: true })
  try {
    const commits = await commands.getExtensionUpstreamCommits()
    useExtensionChecker.setState({ upstreamCommits: commits, loadingUpstream: false })
  } catch {
    useExtensionChecker.setState({ loadingUpstream: false })
  }
}

export async function loadFmhyDiff(sha: string): Promise<void> {
  const state = useExtensionChecker.getState()
  if (state.fmhyDiffs[sha] || state.loadingDiffs[sha]) return
  useExtensionChecker.setState({
    loadingDiffs: { ...state.loadingDiffs, [sha]: true },
  })
  try {
    const diff = await commands.getFmhyCommitMangaDiff(sha)
    useExtensionChecker.setState((prev) => ({
      fmhyDiffs: { ...prev.fmhyDiffs, [sha]: diff },
      loadingDiffs: { ...prev.loadingDiffs, [sha]: false },
    }))
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err)
    useExtensionChecker.setState((prev) => ({
      fmhyDiffs: { ...prev.fmhyDiffs, [sha]: `Failed to load diff: ${msg}` },
      loadingDiffs: { ...prev.loadingDiffs, [sha]: false },
    }))
  }
}

export function ExtensionCheckerDialog() {
  const open = useExtensionChecker((s) => s.dialogOpen)
  return (
    <Dialog open={open} onOpenChange={(next) => useExtensionChecker.setState({ dialogOpen: next })}>
      <DialogContent className='flex h-[84vh] w-[min(960px,calc(100vw-2rem))] max-w-[960px] flex-col gap-0 overflow-hidden p-0 sm:max-w-[960px]'>
        <DialogHeader className='shrink-0 border-b border-border/70 px-5 py-3.5'>
          <DialogTitle className='text-[14px]'>
            Extension Checker, Mirrors &amp; Version History
          </DialogTitle>
          <DialogDescription className='text-[11px]'>
            EverythingMoe Manga/Manhwa Raws, FMHY ★ Manga, Koharu built-in extensions, and Better
            AnymeX Mihon extensions.
          </DialogDescription>
        </DialogHeader>
        <div className='flex min-h-0 flex-1 flex-col overflow-hidden'>
          <ExtensionCheckerPanel embedded={false} />
        </div>
      </DialogContent>
    </Dialog>
  )
}

export function ExtensionChecker() {
  return (
    <div className='liquid-glass-card mt-7 flex min-h-[430px] grow basis-0 flex-col overflow-hidden rounded-2xl border border-border/80 bg-[var(--surface-panel)]'>
      <ExtensionCheckerPanel embedded />
    </div>
  )
}

function ExtensionCheckerPanel({ embedded }: { embedded: boolean }) {
  const report = useExtensionChecker((s) => s.report)
  const history = useExtensionChecker((s) => s.history)
  const checking = useExtensionChecker((s) => s.checking)
  const error = useExtensionChecker((s) => s.error)
  const actionBanner = useExtensionChecker((s) => s.actionBanner)
  const upstreamCommits = useExtensionChecker((s) => s.upstreamCommits)
  const loadingUpstream = useExtensionChecker((s) => s.loadingUpstream)
  const fmhyDiffs = useExtensionChecker((s) => s.fmhyDiffs)
  const loadingDiffs = useExtensionChecker((s) => s.loadingDiffs)

  const [tab, setTab] = useState<CheckerTab>('updates')
  const [sourceFilter, setSourceFilter] = useState<SourceFilter>('all')
  const [query, setQuery] = useState('')
  const [historySub, setHistorySub] = useState<'snapshots' | 'upstream'>('snapshots')
  const [upstreamRepoFilter, setUpstreamRepoFilter] = useState('all')
  const [expandedSnaps, setExpandedSnaps] = useState<Record<string, boolean>>({})
  const [expandedDiffs, setExpandedDiffs] = useState<Record<string, boolean>>({})
  const [busyKey, setBusyKey] = useState<string | null>(null)
  const [pendingUninstall, setPendingUninstall] = useState<{
    ext: MatchedExtensionRecord
    reason?: string
  } | null>(null)

  useEffect(() => {
    void loadCachedExtensionHistory()
    if (!useExtensionChecker.getState().report && !useExtensionChecker.getState().checking) {
      void runExtensionCheck().then((res) => {
        if (!res) return
        if (res.updates.length > 0) setTab('updates')
        else if (res.missingExtensionCount > 0) setTab('missing')
        else if (res.removed.length > 0) setTab('removed')
        else setTab('all')
      })
    }
    const onFocus = () => {
      const state = useExtensionChecker.getState()
      if (state.pendingExternalSync && !state.checking) {
        void runExtensionCheck()
      }
    }
    window.addEventListener('focus', onFocus)
    return () => window.removeEventListener('focus', onFocus)
  }, [])

  const openExternal = (url: string) => {
    void openUrl(url).catch(() => undefined)
  }

  const runAction = async (action: string, ext?: MatchedExtensionRecord) => {
    const key = ext?.stableKey ?? action
    setBusyKey(key)
    useExtensionChecker.setState({ actionBanner: null })
    try {
      const res = await commands.runAnymexExtensionAction(action, ext?.pkgName ?? null)
      useExtensionChecker.setState({
        actionBanner: res.message,
        pendingExternalSync: res.delegatedToAnymex,
      })
      if (!res.delegatedToAnymex || action === 'uninstall') {
        void runExtensionCheck()
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      useExtensionChecker.setState({ actionBanner: msg })
    } finally {
      setBusyKey(null)
    }
  }

  const updateBuiltinPin = async () => {
    setBusyKey('koharu-builtin')
    useExtensionChecker.setState({ actionBanner: null })
    try {
      const res = await commands.updateKoharuBuiltinExtensions()
      useExtensionChecker.setState({ actionBanner: res.message })
      void runExtensionCheck()
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      useExtensionChecker.setState({ actionBanner: msg })
    } finally {
      setBusyKey(null)
    }
  }

  const q = query.trim().toLowerCase()

  const matchesSiteQuery = (r: CuratedSiteCheckResult) => {
    if (sourceFilter !== 'all' && r.entry.sourceId !== sourceFilter) return false
    if (!q) return true
    if (r.entry.name.toLowerCase().includes(q)) return true
    if (r.entry.primaryUrl.toLowerCase().includes(q)) return true
    if (
      r.entry.mirrors.some(
        (m) => m.label.toLowerCase().includes(q) || m.url.toLowerCase().includes(q),
      )
    ) {
      return true
    }
    return r.matches.some(
      (m) =>
        m.name.toLowerCase().includes(q) ||
        (m.pkgName ?? '').toLowerCase().includes(q) ||
        (m.baseUrl ?? '').toLowerCase().includes(q),
    )
  }

  const matchesExtQuery = (m: MatchedExtensionRecord) => {
    if (!q) return true
    return (
      m.name.toLowerCase().includes(q) ||
      (m.pkgName ?? '').toLowerCase().includes(q) ||
      (m.baseUrl ?? '').toLowerCase().includes(q) ||
      (m.curatedSiteName ?? '').toLowerCase().includes(q)
    )
  }

  const upstreamRepos = useMemo(
    () => Array.from(new Set(upstreamCommits.map((c) => c.repoSlug))),
    [upstreamCommits],
  )

  const tabItems: Array<{ id: CheckerTab; label: string; count?: number }> = [
    { id: 'updates', label: 'Updates', count: report?.updates.length ?? 0 },
    { id: 'missing', label: 'Missing / Latest', count: report?.missingInstallable.length ?? 0 },
    { id: 'removed', label: 'Removed', count: report?.removed.length ?? 0 },
    { id: 'mirrors', label: 'Mirrors', count: report?.mirrorResults.length ?? 0 },
    { id: 'unlisted', label: 'Unlisted', count: report?.unlisted.length ?? 0 },
    {
      id: 'builtin',
      label: 'Koharu Built-in',
      count: report?.builtinStatus.builtinSites.length ?? 0,
    },
    { id: 'all', label: 'All Curated', count: report?.totalCuratedSites ?? 0 },
    { id: 'history', label: 'Version History', count: history.length },
  ]

  return (
    <div className='flex min-h-0 flex-1 flex-col overflow-hidden'>
      {/* Top bar: status summary + quick actions */}
      <div
        className={cn(
          'flex shrink-0 flex-col gap-2.5 border-b border-border/70 px-5 py-3.5',
          embedded && 'bg-[var(--surface-titlebar)]/35',
        )}
      >
        <div className='flex flex-wrap items-center justify-between gap-2'>
          <div className='min-w-0'>
            <div className='flex flex-wrap items-center gap-2'>
              <h2 className='text-[13px] font-semibold tracking-[-0.01em]'>
                Extension Checker &amp; Mirror Tracker
              </h2>
              {report?.anymexDetected ? (
                <Badge variant='secondary' className='h-5 text-[10px]'>
                  Better AnymeX synced
                </Badge>
              ) : (
                <Badge variant='outline' className='h-5 text-[10px] text-muted-foreground'>
                  Curated + Koharu built-in
                </Badge>
              )}
              {report && report.builtinStatus.behindCount > 0 && (
                <Badge className='h-5 bg-amber-500/20 text-[10px] text-amber-400 hover:bg-amber-500/25'>
                  koharu-extensions {report.builtinStatus.behindCount} commit(s) behind
                </Badge>
              )}
            </div>
            <p className='mt-0.5 text-[11px] text-muted-foreground'>
              {checking
                ? 'Checking EverythingMoe Raws, FMHY ★ Manga, Mihon repos, and koharu-rs/extensions…'
                : report
                  ? `${report.installedCuratedCount}/${report.totalCuratedSites} sites covered · ${report.totalMirrors} mirrors tracked · Checked ${formatTimestamp(report.checkedAt)}`
                  : 'Inspect curated manga/manhwa raw indexes, mirrors, updates, removals, and history.'}
            </p>
          </div>
          <div className='flex flex-wrap items-center gap-1.5'>
            {report && report.updates.length > 0 && (
              <Button
                size='sm'
                className='h-7 gap-1.5 px-2.5 text-[11px]'
                disabled={busyKey !== null}
                onClick={() => void runAction('update-all')}
              >
                <ArrowUpCircle className='size-3.5' />
                Update All ({report.updates.length})
              </Button>
            )}
            <Button
              size='sm'
              variant='outline'
              className='h-7 gap-1.5 px-2.5 text-[11px]'
              disabled={checking}
              onClick={() => void runExtensionCheck()}
            >
              {checking ? (
                <LoaderCircle className='size-3.5 animate-spin' />
              ) : (
                <RefreshCw className='size-3.5' />
              )}
              Refresh
            </Button>
          </div>
        </div>

        {/* Source quick links */}
        <div className='flex flex-wrap items-center gap-1.5'>
          {CURATED_SOURCES.map((src) => (
            <button
              key={src.id}
              type='button'
              onClick={() => openExternal(src.url)}
              className='inline-flex items-center gap-1 rounded-md border border-border/70 bg-background/60 px-2 py-0.5 text-[10px] text-muted-foreground transition hover:border-primary/50 hover:text-foreground'
            >
              {src.id === 'fmhyMangaStars' && <Star className='size-2.5 text-amber-400' />}
              <span>{src.short}</span>
              <ExternalLink className='size-2.5 opacity-60' />
            </button>
          ))}
        </div>

        {error && (
          <div className='flex items-center gap-2 rounded-lg border border-destructive/40 bg-destructive/10 px-3 py-1.5 text-[11px] text-destructive'>
            <AlertTriangle className='size-3.5 shrink-0' />
            <span className='truncate'>{error}</span>
          </div>
        )}
        {actionBanner && (
          <div className='flex items-center justify-between gap-2 rounded-lg border border-primary/30 bg-primary/10 px-3 py-1.5 text-[11px] text-foreground'>
            <span>{actionBanner}</span>
            <button
              type='button'
              className='text-[10px] text-muted-foreground hover:text-foreground'
              onClick={() => useExtensionChecker.setState({ actionBanner: null })}
            >
              Dismiss
            </button>
          </div>
        )}
        {report && report.sourceErrors.length > 0 && (
          <div className='flex items-center gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-1.5 text-[11px] text-amber-200'>
            <AlertTriangle className='size-3.5 shrink-0 text-amber-400' />
            <span>
              Partial fetch warning (
              {report.sourceErrors.map((e) => sourceShortLabel(e.sourceId)).join(', ')}). Prior
              baseline preserved.
            </span>
          </div>
        )}

        {/* Navigation tabs */}
        <div className='flex flex-wrap items-center gap-1'>
          {tabItems.map((item) => {
            const active = tab === item.id
            return (
              <button
                key={item.id}
                type='button'
                onClick={() => {
                  setTab(item.id)
                  if (item.id === 'history') void loadExtensionUpstreamCommits()
                }}
                className={cn(
                  'inline-flex h-7 items-center gap-1.5 rounded-lg border px-2.5 text-[11px] font-medium transition',
                  active
                    ? 'border-primary/40 bg-primary text-primary-foreground'
                    : 'border-border/70 bg-background/50 text-muted-foreground hover:bg-foreground/[0.06] hover:text-foreground',
                )}
              >
                <span>{item.label}</span>
                {item.count !== undefined && (
                  <span
                    className={cn(
                      'rounded px-1 text-[10px]',
                      active ? 'bg-primary-foreground/20' : 'bg-muted text-foreground/80',
                    )}
                  >
                    {item.count}
                  </span>
                )}
              </button>
            )
          })}
        </div>

        {/* Search + source filter row */}
        {tab !== 'history' && tab !== 'builtin' && (
          <div className='flex flex-wrap items-center gap-2'>
            <div className='relative min-w-[200px] flex-1'>
              <Search className='pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground' />
              <Input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder='Filter sites, mirrors, domains, or extensions…'
                className='h-8 bg-background pl-8 text-[11px]'
              />
            </div>
            {(tab === 'all' || tab === 'missing' || tab === 'mirrors') && (
              <div className='flex flex-wrap items-center gap-1'>
                {(['all', ...CURATED_SOURCES.map((s) => s.id)] as SourceFilter[]).map((src) => (
                  <button
                    key={src}
                    type='button'
                    onClick={() => setSourceFilter(src)}
                    className={cn(
                      'h-7 rounded-md border px-2 text-[10px] font-medium transition',
                      sourceFilter === src
                        ? 'border-primary/50 bg-primary/15 text-primary'
                        : 'border-border/70 bg-background/40 text-muted-foreground hover:text-foreground',
                    )}
                  >
                    {src === 'all'
                      ? `All ${CURATED_SOURCES.length} Indexes`
                      : sourceShortLabel(src)}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Main Scrollable Content */}
      <ScrollArea className='min-h-0 flex-1' viewportClassName='p-5'>
        {tab === 'history' ? (
          <HistoryView
            history={history}
            upstreamCommits={upstreamCommits}
            loadingUpstream={loadingUpstream}
            historySub={historySub}
            setHistorySub={setHistorySub}
            upstreamRepoFilter={upstreamRepoFilter}
            setUpstreamRepoFilter={setUpstreamRepoFilter}
            upstreamRepos={upstreamRepos}
            expandedSnaps={expandedSnaps}
            setExpandedSnaps={setExpandedSnaps}
            expandedDiffs={expandedDiffs}
            setExpandedDiffs={setExpandedDiffs}
            fmhyDiffs={fmhyDiffs}
            loadingDiffs={loadingDiffs}
            onOpenUrl={openExternal}
          />
        ) : !report ? (
          <div className='flex min-h-[240px] flex-col items-center justify-center gap-3 text-center'>
            {checking ? (
              <>
                <LoaderCircle className='size-6 animate-spin text-primary' />
                <p className='text-[12px] text-muted-foreground'>
                  Fetching curated lists, mirrors, and extension repositories…
                </p>
              </>
            ) : (
              <>
                <PackageCheck className='size-8 text-muted-foreground/60' />
                <p className='text-[12px] font-medium'>Ready to check extensions</p>
                <Button size='sm' onClick={() => void runExtensionCheck()}>
                  Check Now
                </Button>
              </>
            )}
          </div>
        ) : tab === 'updates' ? (
          <UpdatesList
            items={report.updates.filter(matchesExtQuery)}
            busyKey={busyKey}
            onAction={(action, ext) => void runAction(action, ext)}
            onRequestUninstall={(ext) => setPendingUninstall({ ext })}
          />
        ) : tab === 'missing' ? (
          <CuratedSiteList
            items={report.missingInstallable.filter(matchesSiteQuery)}
            focusMirrors={false}
            busyKey={busyKey}
            onOpenUrl={openExternal}
            onAction={(action, ext) => void runAction(action, ext)}
            onRequestUninstall={(ext) => setPendingUninstall({ ext })}
            emptyTitle='No missing extensions'
            emptySubtitle='Every installable site and mirror from the curated lists is installed.'
          />
        ) : tab === 'removed' ? (
          <RemovedList
            items={report.removed.filter((r) => {
              if (!q) return true
              return (
                r.title.toLowerCase().includes(q) ||
                (r.primaryUrl ?? '').toLowerCase().includes(q) ||
                (r.extension ? matchesExtQuery(r.extension) : false)
              )
            })}
            busyKey={busyKey}
            onOpenUrl={openExternal}
            onRequestUninstall={(ext, reason) => setPendingUninstall({ ext, reason })}
          />
        ) : tab === 'mirrors' ? (
          <CuratedSiteList
            items={report.mirrorResults.filter(matchesSiteQuery)}
            focusMirrors
            busyKey={busyKey}
            onOpenUrl={openExternal}
            onAction={(action, ext) => void runAction(action, ext)}
            onRequestUninstall={(ext) => setPendingUninstall({ ext })}
            emptyTitle='No mirror entries match your filter'
            emptySubtitle='Clear your search or source filter to view all mirrors.'
          />
        ) : tab === 'unlisted' ? (
          <UpdatesList
            items={report.unlisted.map((u) => u.extension).filter(matchesExtQuery)}
            busyKey={busyKey}
            badgeLabel='Not on the 3 curated lists'
            emptyTitle='No unlisted extensions'
            emptySubtitle='All installed manga extensions match the 3 curated lists or their mirrors.'
            onAction={(action, ext) => void runAction(action, ext)}
            onRequestUninstall={(ext) => setPendingUninstall({ ext })}
          />
        ) : tab === 'builtin' ? (
          <BuiltinKoharuView
            status={report.builtinStatus}
            busy={busyKey === 'koharu-builtin'}
            onUpdatePin={() => void updateBuiltinPin()}
            onOpenUrl={openExternal}
          />
        ) : (
          <CuratedSiteList
            items={report.curatedResults.filter(matchesSiteQuery)}
            focusMirrors={false}
            busyKey={busyKey}
            onOpenUrl={openExternal}
            onAction={(action, ext) => void runAction(action, ext)}
            onRequestUninstall={(ext) => setPendingUninstall({ ext })}
            emptyTitle='No matching curated sites'
            emptySubtitle='Try clearing your search query or source filter.'
          />
        )}
      </ScrollArea>

      {/* Uninstall confirmation dialog (no silent deletions) */}
      <AlertDialog
        open={pendingUninstall !== null}
        onOpenChange={(open) => {
          if (!open) setPendingUninstall(null)
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Uninstall {pendingUninstall?.ext.name}?</AlertDialogTitle>
            <AlertDialogDescription>
              {pendingUninstall?.reason ? `${pendingUninstall.reason}. ` : ''}
              This removes {pendingUninstall?.ext.name} (
              {pendingUninstall ? displayVersion(pendingUninstall.ext) : ''}) from your local Better
              AnymeX extensions.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              className='text-destructive-foreground bg-destructive hover:bg-destructive/90'
              onClick={() => {
                if (!pendingUninstall) return
                const target = pendingUninstall.ext
                setPendingUninstall(null)
                void runAction('uninstall', target)
              }}
            >
              Uninstall
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  )
}

function UpdatesList({
  items,
  busyKey,
  badgeLabel,
  emptyTitle = 'All extensions are up to date',
  emptySubtitle = 'Every installed manga extension matches the latest version in configured repos.',
  onAction,
  onRequestUninstall,
}: {
  items: MatchedExtensionRecord[]
  busyKey: string | null
  badgeLabel?: string
  emptyTitle?: string
  emptySubtitle?: string
  onAction: (action: string, ext: MatchedExtensionRecord) => void
  onRequestUninstall: (ext: MatchedExtensionRecord) => void
}) {
  if (items.length === 0) {
    return (
      <div className='flex min-h-[200px] flex-col items-center justify-center gap-2 text-center'>
        <Check className='size-7 text-emerald-400' />
        <p className='text-[13px] font-semibold'>{emptyTitle}</p>
        <p className='max-w-md text-[11px] text-muted-foreground'>{emptySubtitle}</p>
      </div>
    )
  }

  return (
    <div className='flex min-w-0 flex-col gap-2.5'>
      {items.map((ext) => {
        const busy = busyKey === ext.stableKey
        return (
          <div
            key={ext.stableKey}
            className='flex min-w-0 items-center justify-between gap-3 rounded-xl border border-border/70 bg-background/50 px-3.5 py-2.5'
          >
            <div className='min-w-0 flex-1'>
              <div className='flex flex-wrap items-center gap-1.5'>
                <span className='text-[12px] font-semibold'>{ext.name}</span>
                <Badge variant='secondary' className='h-4 px-1.5 text-[9.5px] uppercase'>
                  {ext.lang}
                </Badge>
                <Badge
                  variant='outline'
                  className={cn(
                    'h-4 px-1.5 text-[9.5px]',
                    ext.hasUpdate && 'border-amber-500/40 bg-amber-500/10 text-amber-400',
                  )}
                >
                  {displayVersion(ext)}
                </Badge>
                {ext.curatedSiteName && (
                  <Badge variant='outline' className='h-4 px-1.5 text-[9.5px]'>
                    {sourceShortLabel(ext.curatedSourceId)}: {ext.curatedSiteName}
                  </Badge>
                )}
                {badgeLabel && (
                  <Badge
                    variant='outline'
                    className='h-4 border-purple-500/35 bg-purple-500/10 px-1.5 text-[9.5px] text-purple-300'
                  >
                    {badgeLabel}
                  </Badge>
                )}
                {ext.isRemovedFromRepo && (
                  <Badge variant='destructive' className='h-4 px-1.5 text-[9.5px]'>
                    Removed from repos
                  </Badge>
                )}
              </div>
              <p className='mt-0.5 truncate text-[10px] text-muted-foreground'>
                {[ext.pkgName, ext.baseUrl].filter(Boolean).join(' · ')}
              </p>
            </div>
            <div className='flex shrink-0 items-center gap-1.5'>
              {ext.hasUpdate && (
                <Button
                  size='sm'
                  className='h-7 gap-1 px-2.5 text-[10.5px]'
                  disabled={busy}
                  onClick={() => onAction('update', ext)}
                >
                  {busy ? (
                    <LoaderCircle className='size-3 animate-spin' />
                  ) : (
                    <ArrowUpCircle className='size-3' />
                  )}
                  Update
                </Button>
              )}
              {ext.isInstalled && !ext.isBuiltinKoharu && (
                <Button
                  size='icon-sm'
                  variant='ghost'
                  className='size-7 text-destructive hover:bg-destructive/10 hover:text-destructive'
                  disabled={busy}
                  onClick={() => onRequestUninstall(ext)}
                  aria-label={`Uninstall ${ext.name}`}
                >
                  <Trash2 className='size-3.5' />
                </Button>
              )}
            </div>
          </div>
        )
      })}
    </div>
  )
}

function CuratedSiteList({
  items,
  focusMirrors,
  busyKey,
  onOpenUrl,
  onAction,
  onRequestUninstall,
  emptyTitle,
  emptySubtitle,
}: {
  items: CuratedSiteCheckResult[]
  focusMirrors: boolean
  busyKey: string | null
  onOpenUrl: (url: string) => void
  onAction: (action: string, ext: MatchedExtensionRecord) => void
  onRequestUninstall: (ext: MatchedExtensionRecord) => void
  emptyTitle: string
  emptySubtitle: string
}) {
  if (items.length === 0) {
    return (
      <div className='flex min-h-[200px] flex-col items-center justify-center gap-2 text-center'>
        <PackageCheck className='size-7 text-muted-foreground/60' />
        <p className='text-[13px] font-semibold'>{emptyTitle}</p>
        <p className='max-w-md text-[11px] text-muted-foreground'>{emptySubtitle}</p>
      </div>
    )
  }

  return (
    <div className='flex min-w-0 flex-col gap-3'>
      {items.map((result) => {
        const { entry } = result
        const activeMirrors = entry.mirrors.filter((m) => !m.retired && !m.isCommunity)
        const retiredMirrors = entry.mirrors.filter((m) => m.retired && !m.isCommunity)
        const communityLinks = entry.mirrors.filter((m) => m.isCommunity)
        const hasMirrorChanges =
          result.addedMirrors.length > 0 ||
          result.removedMirrors.length > 0 ||
          Boolean(result.primaryUrlChangedFrom)

        return (
          <div
            key={entry.id}
            className={cn(
              'rounded-xl border bg-background/50 p-3.5',
              result.isNewlyAddedToList ? 'border-primary/50' : 'border-border/70',
            )}
          >
            <div className='flex items-start justify-between gap-3'>
              <div className='min-w-0 flex-1'>
                <div className='flex flex-wrap items-center gap-1.5'>
                  <span className='text-[12.5px] font-semibold'>
                    {entry.rank ? `#${entry.rank} ` : ''}
                    {entry.name}
                  </span>
                  <Badge variant='secondary' className='h-4 px-1.5 text-[9.5px]'>
                    {sourceShortLabel(entry.sourceId)}
                  </Badge>
                  {entry.isStarred && (
                    <Badge className='h-4 bg-amber-500/20 px-1.5 text-[9.5px] text-amber-400'>
                      ★ Starred
                    </Badge>
                  )}
                  {(entry.isNew || result.isNewlyAddedToList) && (
                    <Badge className='h-4 bg-emerald-500/20 px-1.5 text-[9.5px] text-emerald-400'>
                      {result.isNewlyAddedToList ? 'NEW IN LIST' : 'NEW'}
                    </Badge>
                  )}
                  {result.supportedByKoharuGallery && (
                    <Badge className='h-4 bg-primary/20 px-1.5 text-[9.5px] text-primary'>
                      Koharu Gallery Built-in
                    </Badge>
                  )}
                  {hasMirrorChanges && (
                    <Badge className='h-4 bg-cyan-500/20 px-1.5 text-[9.5px] text-cyan-300'>
                      MIRROR CHANGED
                    </Badge>
                  )}
                </div>

                <button
                  type='button'
                  onClick={() => onOpenUrl(entry.primaryUrl)}
                  className='mt-1 inline-flex items-center gap-1 text-[11px] text-primary hover:underline'
                >
                  <span>{entry.primaryUrl}</span>
                  <ExternalLink className='size-3' />
                </button>

                {result.primaryUrlChangedFrom && (
                  <p className='mt-0.5 text-[10px] text-amber-400'>
                    Primary domain rotated from {result.primaryUrlChangedFrom}
                  </p>
                )}
                {entry.note && (
                  <p className='mt-1 text-[10.5px] text-muted-foreground'>{entry.note}</p>
                )}
              </div>
              <Button
                size='sm'
                variant='ghost'
                className='h-7 gap-1 px-2 text-[10.5px] text-muted-foreground'
                onClick={() => onOpenUrl(entry.primaryUrl)}
              >
                <ExternalLink className='size-3' /> Open
              </Button>
            </div>

            {(activeMirrors.length > 0 ||
              retiredMirrors.length > 0 ||
              communityLinks.length > 0) && (
              <div className='mt-2.5 flex flex-wrap gap-1.5'>
                {activeMirrors.map((m) => (
                  <MirrorChip
                    key={m.url}
                    mirror={m}
                    isNew={result.addedMirrors.includes(m.url)}
                    onOpenUrl={onOpenUrl}
                  />
                ))}
                {(focusMirrors || retiredMirrors.length > 0) &&
                  retiredMirrors.map((m) => (
                    <MirrorChip key={m.url} mirror={m} isNew={false} onOpenUrl={onOpenUrl} />
                  ))}
                {communityLinks.map((m) => (
                  <MirrorChip key={m.url} mirror={m} isNew={false} onOpenUrl={onOpenUrl} />
                ))}
              </div>
            )}

            {result.removedMirrors.length > 0 && (
              <p className='mt-1.5 text-[10px] text-destructive'>
                Dropped mirrors: {result.removedMirrors.join(', ')}
              </p>
            )}

            <div className='mt-2.5 flex min-w-0 flex-col gap-1.5'>
              {result.matches.length === 0 ? (
                <div className='flex items-center justify-between rounded-lg bg-muted/40 px-3 py-2 text-[11px] text-muted-foreground'>
                  <span>No matching Mihon or Koharu extension found for this site/mirrors.</span>
                  <Button
                    size='sm'
                    variant='ghost'
                    className='h-6 px-2 text-[10px]'
                    onClick={() => onOpenUrl(entry.primaryUrl)}
                  >
                    Open Site
                  </Button>
                </div>
              ) : (
                result.matches.map((ext) => {
                  const busy = busyKey === ext.stableKey
                  return (
                    <div
                      key={ext.stableKey}
                      className='flex items-center justify-between gap-2 rounded-lg bg-muted/40 px-3 py-2'
                    >
                      <div className='min-w-0 flex-1'>
                        <div className='flex flex-wrap items-center gap-1.5'>
                          <span className='text-[11.5px] font-medium'>{ext.name}</span>
                          <Badge variant='secondary' className='h-4 px-1 text-[9px] uppercase'>
                            {ext.lang}
                          </Badge>
                          <Badge variant='outline' className='h-4 px-1.5 text-[9.5px]'>
                            {displayVersion(ext)}
                          </Badge>
                          {ext.matchedVia !== 'primary' && (
                            <Badge className='h-4 bg-cyan-500/15 px-1.5 text-[9px] text-cyan-300'>
                              via {ext.matchedVia}
                            </Badge>
                          )}
                          {ext.domainDrifted && (
                            <Badge className='h-4 bg-orange-500/15 px-1.5 text-[9px] text-orange-300'>
                              Domain drift: {hostOf(ext.baseUrl)}
                            </Badge>
                          )}
                        </div>
                        <p className='truncate text-[10px] text-muted-foreground'>
                          {[ext.pkgName, ext.baseUrl].filter(Boolean).join(' · ')}
                        </p>
                      </div>
                      <div className='flex shrink-0 items-center gap-1'>
                        {ext.isBuiltinKoharu ? (
                          <Badge className='h-6 bg-emerald-500/15 px-2 text-[10px] text-emerald-400'>
                            Built-in
                          </Badge>
                        ) : !ext.isInstalled ? (
                          <Button
                            size='sm'
                            className='h-6 gap-1 px-2 text-[10px]'
                            disabled={busy}
                            onClick={() => onAction('install', ext)}
                          >
                            {busy ? (
                              <LoaderCircle className='size-3 animate-spin' />
                            ) : (
                              <Download className='size-3' />
                            )}
                            Install
                          </Button>
                        ) : ext.hasUpdate ? (
                          <Button
                            size='sm'
                            className='h-6 gap-1 px-2 text-[10px]'
                            disabled={busy}
                            onClick={() => onAction('update', ext)}
                          >
                            {busy ? (
                              <LoaderCircle className='size-3 animate-spin' />
                            ) : (
                              <ArrowUpCircle className='size-3' />
                            )}
                            Update
                          </Button>
                        ) : (
                          <Badge className='h-6 bg-emerald-500/15 px-2 text-[10px] text-emerald-400'>
                            Installed
                          </Badge>
                        )}
                        {ext.isInstalled && !ext.isBuiltinKoharu && (
                          <Button
                            size='icon-sm'
                            variant='ghost'
                            className='size-6 text-destructive hover:bg-destructive/10 hover:text-destructive'
                            disabled={busy}
                            onClick={() => onRequestUninstall(ext)}
                            aria-label={`Uninstall ${ext.name}`}
                          >
                            <Trash2 className='size-3' />
                          </Button>
                        )}
                      </div>
                    </div>
                  )
                })
              )}
            </div>
          </div>
        )
      })}
    </div>
  )
}

function MirrorChip({
  mirror,
  isNew,
  onOpenUrl,
}: {
  mirror: CuratedMirrorLink
  isNew: boolean
  onOpenUrl: (url: string) => void
}) {
  const host = hostOf(mirror.url)
  return (
    <button
      type='button'
      onClick={() => onOpenUrl(mirror.url)}
      className={cn(
        'inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[10px] transition hover:brightness-110',
        mirror.isCommunity
          ? 'border-border/60 bg-muted/40 text-muted-foreground'
          : mirror.retired
            ? 'border-destructive/35 bg-destructive/10 text-muted-foreground line-through'
            : isNew
              ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
              : 'border-cyan-500/35 bg-cyan-500/10 text-cyan-200',
      )}
    >
      <GitFork className='size-2.5 shrink-0' />
      <span>
        {mirror.retired ? 'Retired · ' : isNew ? '+NEW · ' : ''}
        {mirror.label} ({host})
      </span>
    </button>
  )
}

function RemovedList({
  items,
  busyKey,
  onOpenUrl,
  onRequestUninstall,
}: {
  items: RemovedExtensionRecord[]
  busyKey: string | null
  onOpenUrl: (url: string) => void
  onRequestUninstall: (ext: MatchedExtensionRecord, reason: string) => void
}) {
  if (items.length === 0) {
    return (
      <div className='flex min-h-[200px] flex-col items-center justify-center gap-2 text-center'>
        <Check className='size-7 text-emerald-400' />
        <p className='text-[13px] font-semibold'>No removed or obsolete extensions</p>
        <p className='max-w-md text-[11px] text-muted-foreground'>
          Nothing was dropped from the 3 curated lists since your last snapshot, and all installed
          extensions remain in configured repos.
        </p>
      </div>
    )
  }

  const reasonLabel = (r: RemovedExtensionRecord['reason']) => {
    switch (r) {
      case 'droppedFromCuratedList':
        return 'Removed from curated list'
      case 'removedFromRepo':
        return 'Removed from extension repos'
      case 'droppedAndRemovedFromRepo':
        return 'Removed from list & repos'
    }
  }

  return (
    <div className='flex min-w-0 flex-col gap-2.5'>
      {items.map((item, idx) => {
        const ext = item.extension
        const reason = reasonLabel(item.reason)
        const busy = ext ? busyKey === ext.stableKey : false
        return (
          <div
            key={`${item.siteId ?? item.title}-${idx}`}
            className='flex items-start justify-between gap-3 rounded-xl border border-destructive/35 bg-destructive/5 p-3.5'
          >
            <div className='min-w-0 flex-1'>
              <div className='flex flex-wrap items-center gap-1.5'>
                <PackageX className='size-3.5 text-destructive' />
                <span className='text-[12.5px] font-semibold'>{item.title}</span>
                <Badge variant='destructive' className='h-4 px-1.5 text-[9.5px]'>
                  {reason}
                </Badge>
                {item.sourceId && (
                  <Badge variant='secondary' className='h-4 px-1.5 text-[9.5px]'>
                    {sourceShortLabel(item.sourceId)}
                  </Badge>
                )}
              </div>
              {item.primaryUrl && (
                <p className='mt-1 truncate text-[10.5px] text-muted-foreground'>
                  {item.primaryUrl}
                </p>
              )}
              {item.mirrors.length > 0 && (
                <div className='mt-2 flex flex-wrap gap-1'>
                  {item.mirrors.map((m) => (
                    <MirrorChip key={m.url} mirror={m} isNew={false} onOpenUrl={onOpenUrl} />
                  ))}
                </div>
              )}
            </div>
            {ext && ext.isInstalled && (
              <Button
                size='sm'
                variant='destructive'
                className='h-7 gap-1 px-2.5 text-[10.5px]'
                disabled={busy}
                onClick={() => onRequestUninstall(ext, reason)}
              >
                {busy ? (
                  <LoaderCircle className='size-3 animate-spin' />
                ) : (
                  <Trash2 className='size-3' />
                )}
                Uninstall
              </Button>
            )}
          </div>
        )
      })}
    </div>
  )
}

function BuiltinKoharuView({
  status,
  busy,
  onUpdatePin,
  onOpenUrl,
}: {
  status: ExtensionCheckerReport['builtinStatus']
  busy: boolean
  onUpdatePin: () => void
  onOpenUrl: (url: string) => void
}) {
  return (
    <div className='flex min-w-0 flex-col gap-4'>
      <div className='rounded-xl border border-border/70 bg-background/55 p-4'>
        <div className='flex flex-wrap items-center justify-between gap-3'>
          <div>
            <div className='flex items-center gap-2'>
              <Layers className='size-4 text-primary' />
              <h3 className='text-[13px] font-semibold'>
                Built-in Koharu Extensions (`koharu-rs/extensions`)
              </h3>
            </div>
            <p className='mt-1 text-[11px] text-muted-foreground'>
              Pinned revision:{' '}
              <code className='rounded bg-muted px-1 py-0.5 text-[10px]'>
                {status.pinnedRev.slice(0, 8) || 'unknown'}
              </code>
              {status.latestRev && (
                <>
                  {' · '}Latest upstream:{' '}
                  <code className='rounded bg-muted px-1 py-0.5 text-[10px]'>
                    {status.latestRev.slice(0, 8)}
                  </code>
                </>
              )}
            </p>
            {status.latestMessage && (
              <p className='mt-1 text-[11px] text-foreground/85'>{status.latestMessage}</p>
            )}
          </div>
          <div className='flex items-center gap-2'>
            <Button
              size='sm'
              variant='outline'
              className='h-7 gap-1 px-2.5 text-[10.5px]'
              onClick={() => onOpenUrl('https://github.com/koharu-rs/extensions')}
            >
              <ExternalLink className='size-3' /> GitHub
            </Button>
            {status.behindCount > 0 && status.canUpdateLocalWorkspace && (
              <Button
                size='sm'
                className='h-7 gap-1 px-2.5 text-[10.5px]'
                disabled={busy}
                onClick={onUpdatePin}
              >
                {busy ? (
                  <LoaderCircle className='size-3 animate-spin' />
                ) : (
                  <Sparkles className='size-3' />
                )}
                Pin Latest ({status.behindCount} ahead)
              </Button>
            )}
          </div>
        </div>
      </div>

      <div className='grid grid-cols-1 gap-2 sm:grid-cols-2'>
        {status.builtinSites.map((site) => (
          <div
            key={site.id}
            className='flex items-center justify-between gap-2 rounded-lg border border-border/60 bg-background/40 px-3 py-2'
          >
            <div className='min-w-0'>
              <p className='truncate text-[12px] font-medium'>{site.name}</p>
              <p className='text-[10px] text-muted-foreground'>{site.id}</p>
            </div>
            {site.matchedCuratedNames.length > 0 && (
              <Badge className='h-5 shrink-0 bg-emerald-500/15 text-[9.5px] text-emerald-400'>
                Curated: {site.matchedCuratedNames[0]}
              </Badge>
            )}
          </div>
        ))}
      </div>
    </div>
  )
}

function HistoryView({
  history,
  upstreamCommits,
  loadingUpstream,
  historySub,
  setHistorySub,
  upstreamRepoFilter,
  setUpstreamRepoFilter,
  upstreamRepos,
  expandedSnaps,
  setExpandedSnaps,
  expandedDiffs,
  setExpandedDiffs,
  fmhyDiffs,
  loadingDiffs,
  onOpenUrl,
}: {
  history: CheckerHistorySnapshot[]
  upstreamCommits: ExtensionUpstreamCommit[]
  loadingUpstream: boolean
  historySub: 'snapshots' | 'upstream'
  setHistorySub: (next: 'snapshots' | 'upstream') => void
  upstreamRepoFilter: string
  setUpstreamRepoFilter: (repo: string) => void
  upstreamRepos: string[]
  expandedSnaps: Record<string, boolean>
  setExpandedSnaps: React.Dispatch<React.SetStateAction<Record<string, boolean>>>
  expandedDiffs: Record<string, boolean>
  setExpandedDiffs: React.Dispatch<React.SetStateAction<Record<string, boolean>>>
  fmhyDiffs: Record<string, string>
  loadingDiffs: Record<string, boolean>
  onOpenUrl: (url: string) => void
}) {
  const filteredCommits =
    upstreamRepoFilter === 'all'
      ? upstreamCommits
      : upstreamCommits.filter((c) => c.repoSlug === upstreamRepoFilter)

  return (
    <div className='flex min-w-0 flex-col gap-3'>
      <div className='flex flex-wrap items-center justify-between gap-2'>
        <div className='flex items-center gap-1.5'>
          <Button
            size='sm'
            variant={historySub === 'snapshots' ? 'default' : 'outline'}
            className='h-7 gap-1.5 px-2.5 text-[11px]'
            onClick={() => setHistorySub('snapshots')}
          >
            <History className='size-3.5' />
            Local Snapshots ({history.length})
          </Button>
          <Button
            size='sm'
            variant={historySub === 'upstream' ? 'default' : 'outline'}
            className='h-7 gap-1.5 px-2.5 text-[11px]'
            onClick={() => {
              setHistorySub('upstream')
              void loadExtensionUpstreamCommits()
            }}
          >
            <GitCommitHorizontal className='size-3.5' />
            Upstream Commits ({upstreamCommits.length})
          </Button>
        </div>
        {historySub === 'upstream' && (
          <Button
            size='sm'
            variant='ghost'
            className='h-7 gap-1 px-2 text-[10.5px]'
            disabled={loadingUpstream}
            onClick={() => void loadExtensionUpstreamCommits(true)}
          >
            {loadingUpstream ? (
              <LoaderCircle className='size-3 animate-spin' />
            ) : (
              <RefreshCw className='size-3' />
            )}
            Refresh Commits
          </Button>
        )}
      </div>

      {historySub === 'snapshots' ? (
        history.length === 0 ? (
          <div className='flex min-h-[180px] flex-col items-center justify-center gap-2 text-center text-[11px] text-muted-foreground'>
            <History className='size-7 opacity-60' />
            <p>No local snapshots yet. Click Refresh to record your baseline.</p>
          </div>
        ) : (
          <div className='flex min-w-0 flex-col gap-2'>
            {history.map((snap, idx) => {
              const open = expandedSnaps[snap.id] ?? idx === 0
              return (
                <div key={snap.id} className='rounded-xl border border-border/70 bg-background/50'>
                  <button
                    type='button'
                    onClick={() => setExpandedSnaps((prev) => ({ ...prev, [snap.id]: !open }))}
                    className='flex w-full items-center gap-2.5 px-3.5 py-2.5 text-left'
                  >
                    <Badge variant='secondary' className='h-4 px-1.5 text-[9.5px] uppercase'>
                      {snap.trigger}
                    </Badge>
                    <div className='min-w-0 flex-1'>
                      <p className='truncate text-[12px] font-medium'>{snap.summary}</p>
                      <p className='text-[10px] text-muted-foreground'>
                        {formatTimestamp(snap.timestamp)} · {snap.changes.length} event(s)
                      </p>
                    </div>
                    {open ? (
                      <ChevronDown className='size-4 text-muted-foreground' />
                    ) : (
                      <ChevronRight className='size-4 text-muted-foreground' />
                    )}
                  </button>
                  {open && snap.changes.length > 0 && (
                    <div className='flex min-w-0 flex-col gap-1.5 border-t border-border/60 px-3.5 py-2.5'>
                      {snap.changes.map((ch, cIdx) => (
                        <div
                          key={cIdx}
                          className='flex items-start justify-between gap-2 text-[11px]'
                        >
                          <div className='min-w-0'>
                            <span
                              className={cn(
                                'font-medium',
                                (ch.kind === 'site_added' ||
                                  ch.kind === 'mirror_added' ||
                                  ch.kind === 'ext_installed') &&
                                  'text-emerald-400',
                                (ch.kind === 'site_removed' ||
                                  ch.kind === 'mirror_removed' ||
                                  ch.kind === 'ext_uninstalled') &&
                                  'text-destructive',
                                (ch.kind === 'ext_updated' || ch.kind === 'ext_update_detected') &&
                                  'text-amber-400',
                              )}
                            >
                              {ch.title}
                            </span>
                            {ch.detail && (
                              <p className='truncate text-[10px] text-muted-foreground'>
                                {ch.detail}
                              </p>
                            )}
                          </div>
                          {ch.url && (
                            <Button
                              size='icon-sm'
                              variant='ghost'
                              className='size-6 shrink-0'
                              onClick={() => onOpenUrl(ch.url!)}
                            >
                              <ExternalLink className='size-3' />
                            </Button>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        )
      ) : (
        <div className='flex min-w-0 flex-col gap-2.5'>
          <div className='flex flex-wrap gap-1'>
            {(['all', ...upstreamRepos] as string[]).map((slug) => (
              <button
                key={slug}
                type='button'
                onClick={() => setUpstreamRepoFilter(slug)}
                className={cn(
                  'h-6 rounded-md border px-2 text-[10px] font-medium',
                  upstreamRepoFilter === slug
                    ? 'border-primary/50 bg-primary/15 text-primary'
                    : 'border-border/70 bg-background/40 text-muted-foreground hover:text-foreground',
                )}
              >
                {slug === 'all' ? `All Repos (${upstreamCommits.length})` : slug}
              </button>
            ))}
          </div>

          {loadingUpstream && filteredCommits.length === 0 ? (
            <div className='flex min-h-[140px] items-center justify-center'>
              <LoaderCircle className='size-5 animate-spin text-primary' />
            </div>
          ) : (
            filteredCommits.map((commit) => {
              const showDiff = Boolean(expandedDiffs[commit.sha])
              const diffText = fmhyDiffs[commit.sha]
              const loadingDiff = Boolean(loadingDiffs[commit.sha])
              return (
                <div
                  key={`${commit.repoSlug}-${commit.sha}`}
                  className='rounded-xl border border-border/70 bg-background/50 p-3'
                >
                  <div className='flex flex-wrap items-center justify-between gap-2'>
                    <div className='flex flex-wrap items-center gap-1.5'>
                      <Badge
                        variant='secondary'
                        className={cn(
                          'h-4 px-1.5 text-[9.5px]',
                          commit.isFmhy && 'bg-amber-500/20 text-amber-400',
                          commit.isKoharuExtensions && 'bg-primary/20 text-primary',
                        )}
                      >
                        {commit.label}
                      </Badge>
                      <code className='rounded bg-muted px-1.5 py-0.5 text-[10px]'>
                        {commit.shortSha}
                      </code>
                    </div>
                    <span className='text-[10px] text-muted-foreground'>
                      {formatTimestamp(commit.date)}
                    </span>
                  </div>
                  <p className='mt-1.5 text-[12px] font-medium'>{commit.message}</p>
                  <div className='mt-1.5 flex items-center justify-between gap-2'>
                    <span className='text-[10px] text-muted-foreground'>by {commit.author}</span>
                    <div className='flex items-center gap-1'>
                      {commit.isFmhy && (
                        <Button
                          size='sm'
                          variant='ghost'
                          className='h-6 px-2 text-[10px]'
                          onClick={() => {
                            const next = !showDiff
                            setExpandedDiffs((prev) => ({ ...prev, [commit.sha]: next }))
                            if (next) void loadFmhyDiff(commit.sha)
                          }}
                        >
                          {showDiff ? 'Hide # Manga Diff' : 'View # Manga Diff'}
                        </Button>
                      )}
                      <Button
                        size='sm'
                        variant='ghost'
                        className='h-6 gap-1 px-2 text-[10px]'
                        onClick={() => onOpenUrl(commit.htmlUrl)}
                      >
                        GitHub <ExternalLink className='size-2.5' />
                      </Button>
                    </div>
                  </div>
                  {showDiff && (
                    <pre className='mt-2 max-h-56 overflow-auto rounded-lg bg-muted/60 p-2.5 font-mono text-[10px] leading-relaxed'>
                      {loadingDiff && !diffText
                        ? 'Loading docs/reading.md diff…'
                        : (diffText ?? '').split('\n').map((line, i) => (
                            <span
                              key={i}
                              className={cn(
                                'block',
                                line.startsWith('+')
                                  ? 'text-emerald-400'
                                  : line.startsWith('-')
                                    ? 'text-destructive'
                                    : 'text-muted-foreground',
                              )}
                            >
                              {line}
                            </span>
                          ))}
                    </pre>
                  )}
                </div>
              )
            })
          )}
        </div>
      )}
    </div>
  )
}
