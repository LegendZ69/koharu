'use client'

import { getVersion } from '@tauri-apps/api/app'
import { Channel } from '@tauri-apps/api/core'
import { openUrl } from '@tauri-apps/plugin-opener'
import { relaunch } from '@tauri-apps/plugin-process'
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  ChevronDown,
  ChevronRight,
  CircleCheck,
  Copy,
  Download,
  ExternalLink,
  FileCode2,
  FileDiff,
  GitBranch,
  GitCommitHorizontal,
  Hammer,
  History,
  LoaderCircle,
  RefreshCw,
} from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Trans, useTranslation } from 'react-i18next'
import { create } from 'zustand'

import { Markdown } from '@/components/controls/Markdown'
import { cldrLocales } from '@/lib/i18n'
import {
  commands,
  type ChangelogDetails,
  type CommitCheck,
  type CommitDetail,
  type CommitInfo,
  type DiffFile,
  type LocalRebuildEvent,
  type LocalUpdateResult,
  type ReleaseEntry,
  type RepoKind,
  type RepoUpdateInfo,
  type UpdateDownloadEvent,
  type UpdateOverview,
} from '@koharu/ipc/protocol'
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogMedia,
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
import { Progress, ProgressValue } from '@koharu/ui/components/progress'
import { ScrollArea } from '@koharu/ui/components/scroll-area'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@koharu/ui/components/tabs'
import { cn } from '@koharu/ui/lib/utils'

type DialogState =
  | { kind: 'checking' }
  | { kind: 'checkError'; message: string }
  | { kind: 'latest'; version: string; overview: UpdateOverview | null }
  | { kind: 'available'; release: ReleaseEntry; overview: UpdateOverview }
  | {
      kind: 'downloading'
      release: ReleaseEntry
      mode: 'install' | 'download'
      downloaded: number
      total: number | null
      stage: 'downloading' | 'installing'
    }
  | { kind: 'downloaded'; release: ReleaseEntry; savedPath: string }
  | { kind: 'localSyncing'; repo: RepoKind }
  | { kind: 'localSynced'; repo: RepoKind; result: LocalUpdateResult }
  | { kind: 'rebuilding'; repo: RepoKind | null; stage: string }
  | { kind: 'rebuildError'; repo: RepoKind | null; message: string }
  | { kind: 'error'; release: ReleaseEntry; mode: 'install' | 'download'; message: string }

type HistorySection = 'changelog' | 'releases' | 'commits'

interface ChangelogRequest {
  repo: RepoKind
  baseRef: string | null
  headRef: string | null
}

interface CommitDetailRequest {
  repo: RepoKind
  sha: string
}

interface UpdaterStore {
  dialog: DialogState | null
  overview: UpdateOverview | null
  historyOpen: boolean
  historyRepo: RepoKind
  historySection: HistorySection
  historyLoading: boolean
  historyError: string | null
  changelogTarget: ChangelogRequest | null
  selectedCommit: CommitDetailRequest | null
  expandedReleaseTag: string | null
}

export const useUpdater = create<UpdaterStore>()(() => ({
  dialog: null,
  overview: null,
  historyOpen: false,
  historyRepo: 'fork',
  historySection: 'releases',
  historyLoading: false,
  historyError: null,
  changelogTarget: null,
  selectedCommit: null,
  expandedReleaseTag: null,
}))

const setDialog = (dialog: DialogState | null) => useUpdater.setState({ dialog })

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/** Fetches commit & release status from both fork and upstream, updating cached overview. */
export async function refreshUpdateOverview(force: boolean): Promise<UpdateOverview> {
  useUpdater.setState({ historyLoading: true, historyError: null })
  try {
    const overview = await commands.checkUpdates(force)
    useUpdater.setState({ overview, historyLoading: false, historyError: null })
    return overview
  } catch (error) {
    const message = errorMessage(error)
    useUpdater.setState({ historyLoading: false, historyError: message })
    throw error
  }
}

/** Checks for updates across fork and upstream. At launch (`asked = false`), only opens a dialog
 * when the fork has a newer installable release; when user-requested (`asked = true`), shows
 * checking status, latest commit comparison for both repos, and any available release. */
export async function checkForUpdates(asked: boolean): Promise<void> {
  if (asked) {
    setDialog({ kind: 'checking' })
  }

  try {
    const overview = await refreshUpdateOverview(asked)
    const forkCandidate = overview.fork.latestRelease?.isUpdateCandidate
      ? overview.fork.latestRelease
      : null
    const upstreamCandidate = overview.upstream.latestRelease?.isUpdateCandidate
      ? overview.upstream.latestRelease
      : null
    const candidate = asked ? (forkCandidate ?? upstreamCandidate) : forkCandidate
    const current = useUpdater.getState().dialog
    if (current && current.kind !== 'checking') return

    if (candidate) {
      setDialog({ kind: 'available', release: candidate, overview })
    } else if (asked) {
      const hasAnyData = Boolean(
        overview.fork.latestRelease ||
        overview.upstream.latestRelease ||
        overview.fork.commitCheck ||
        overview.upstream.commitCheck,
      )
      const releaseCheckError = !hasAnyData ? (overview.upstream.error ?? overview.fork.error) : null
      if (releaseCheckError) {
        setDialog({ kind: 'checkError', message: releaseCheckError })
        return
      }
      const version = overview.build.version || (await getVersion().catch(() => '0.0.0'))
      setDialog({ kind: 'latest', version, overview })
    }
  } catch (error) {
    if (!asked) return
    const current = useUpdater.getState().dialog
    if (current && current.kind !== 'checking') return
    setDialog({ kind: 'checkError', message: errorMessage(error) })
  }
}

/** Opens the Version History dialog, loading remote releases and commits if needed. */
export function openVersionHistory(repo?: RepoKind, section?: HistorySection): void {
  const state = useUpdater.getState()
  useUpdater.setState({
    historyOpen: true,
    selectedCommit: null,
    ...(repo ? { historyRepo: repo } : {}),
    ...(section ? { historySection: section } : {}),
  })
  if (!state.overview && !state.historyLoading) {
    void refreshUpdateOverview(false).catch(() => undefined)
  }
}

/** Opens the in-app Full Changelog ("What's New") diff view without leaving the app for GitHub. */
export function openFullChangelog(
  repo: RepoKind,
  baseRef: string | null = null,
  headRef: string | null = null,
): void {
  const state = useUpdater.getState()
  useUpdater.setState({
    dialog: null,
    historyOpen: true,
    historyRepo: repo,
    historySection: 'changelog',
    changelogTarget: { repo, baseRef, headRef },
    selectedCommit: null,
  })
  if (!state.overview && !state.historyLoading) {
    void refreshUpdateOverview(false).catch(() => undefined)
  }
}

/** Opens the in-app Commit Detail & Diff view for a specific commit SHA. */
export function openCommitDetail(repo: RepoKind, sha: string): void {
  const state = useUpdater.getState()
  useUpdater.setState({
    dialog: null,
    historyOpen: true,
    historyRepo: repo,
    selectedCommit: { repo, sha },
  })
  if (!state.overview && !state.historyLoading) {
    void refreshUpdateOverview(false).catch(() => undefined)
  }
}

/** Intercepts GitHub commit/compare/release links inside Markdown notes and opens them in-app. */
function handleChangelogLink(url: string): boolean {
  try {
    const parsed = new URL(url)
    if (parsed.hostname !== 'github.com') return false
    const parts = parsed.pathname.split('/').filter(Boolean)
    if (parts.length < 4) return false
    const slug = `${parts[0]}/${parts[1]}`.toLowerCase()
    const repo: RepoKind | null =
      slug === 'legendz69/koharu' ? 'fork' : slug === 'koharu-rs/koharu' ? 'upstream' : null
    if (!repo) return false

    if (parts[2] === 'commit' && parts[3]) {
      openCommitDetail(repo, parts[3])
      return true
    }
    if (parts[2] === 'compare' && parts[3]) {
      const range = decodeURIComponent(parts.slice(3).join('/'))
      const sep = range.includes('...') ? '...' : '..'
      const [base, head] = range.split(sep)
      openFullChangelog(repo, base || null, head || null)
      return true
    }
    if (parts[2] === 'releases' && parts[3] === 'tag' && parts[4]) {
      const tag = decodeURIComponent(parts[4])
      useUpdater.setState({
        dialog: null,
        historyOpen: true,
        historyRepo: repo,
        historySection: 'releases',
        selectedCommit: null,
        expandedReleaseTag: tag,
      })
      return true
    }
  } catch {
    return false
  }
  return false
}

export function useUpdateOverview() {
  return useUpdater((state) => state.overview)
}

export function hasPendingUpdateOrCommits(overview: UpdateOverview | null): boolean {
  if (!overview) return false
  return Boolean(
    overview.fork.latestRelease?.isUpdateCandidate ||
    overview.upstream.latestRelease?.isUpdateCandidate ||
    (overview.fork.commitCheck?.behindBy ?? 0) > 0 ||
    (overview.upstream.commitCheck?.behindBy ?? 0) > 0 ||
    overview.build.localAheadOfBuild,
  )
}

function repoHasIncomingCommits(info: RepoUpdateInfo): boolean {
  const status = info.commitCheck?.status
  return status === 'behind' || (status === 'diverged' && (info.commitCheck?.behindBy ?? 0) > 0)
}

function defaultChangelogRepo(overview: UpdateOverview): RepoKind {
  if (repoHasIncomingCommits(overview.fork)) return 'fork'
  if (repoHasIncomingCommits(overview.upstream)) return 'upstream'
  return overview.fork.commitCheck ? 'fork' : 'upstream'
}

function releaseVersionLabel(release: ReleaseEntry): string {
  return release.version ?? release.tagName
}

function formatDate(value: string | null | undefined, language: string, withTime = true): string {
  if (!value) return ''
  const parsed = new Date(value)
  if (Number.isNaN(parsed.getTime())) return value
  const locale = cldrLocales[language] ?? language
  return new Intl.DateTimeFormat(
    locale,
    withTime ? { dateStyle: 'medium', timeStyle: 'short' } : { dateStyle: 'medium' },
  ).format(parsed)
}

function formatMegabytes(bytes: number, language: string): string {
  const locale = cldrLocales[language] ?? language
  return new Intl.NumberFormat(locale, {
    style: 'unit',
    unit: 'megabyte',
    unitDisplay: 'short',
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  }).format(bytes / 1e6)
}

function startInstall(release: ReleaseEntry): void {
  let downloaded = 0
  let total: number | null = null
  let stage: 'downloading' | 'installing' = 'downloading'

  setDialog({
    kind: 'downloading',
    release,
    mode: 'install',
    downloaded,
    total,
    stage,
  })

  const channel = new Channel<UpdateDownloadEvent>()
  channel.onmessage = (event) => {
    if (event.event === 'started') {
      downloaded = 0
      total = event.data.contentLength ?? null
    } else if (event.event === 'progress') {
      downloaded += event.data.chunkLength
    } else if (event.event === 'installing') {
      stage = 'installing'
    }
    setDialog({
      kind: 'downloading',
      release,
      mode: 'install',
      downloaded,
      total,
      stage,
    })
  }

  void commands
    .installUpdate(release.repo, release.tagName, channel)
    .then(async (needsRelaunch) => {
      if (needsRelaunch) {
        await relaunch()
      } else {
        setDialog(null)
      }
    })
    .catch((error: unknown) => {
      setDialog({
        kind: 'error',
        release,
        mode: 'install',
        message: errorMessage(error),
      })
    })
}

function startDownloadAsset(release: ReleaseEntry): void {
  let downloaded = 0
  let total: number | null = null

  setDialog({
    kind: 'downloading',
    release,
    mode: 'download',
    downloaded,
    total,
    stage: 'downloading',
  })

  const channel = new Channel<UpdateDownloadEvent>()
  channel.onmessage = (event) => {
    if (event.event === 'started') {
      downloaded = 0
      total = event.data.contentLength ?? null
    } else if (event.event === 'progress') {
      downloaded += event.data.chunkLength
    }
    setDialog({
      kind: 'downloading',
      release,
      mode: 'download',
      downloaded,
      total,
      stage: 'downloading',
    })
  }

  void commands
    .downloadReleaseAsset(release.repo, release.tagName, channel)
    .then((savedPath) => {
      setDialog({ kind: 'downloaded', release, savedPath })
    })
    .catch((error: unknown) => {
      setDialog({
        kind: 'error',
        release,
        mode: 'download',
        message: errorMessage(error),
      })
    })
}

function startSyncLocalRepo(repo: RepoKind): void {
  setDialog({ kind: 'localSyncing', repo })
  void commands
    .syncLocalRepo(repo)
    .then((result) => {
      setDialog({ kind: 'localSynced', repo, result })
      void refreshUpdateOverview(true).catch(() => undefined)
    })
    .catch((error: unknown) => {
      setDialog({ kind: 'checkError', message: errorMessage(error) })
    })
}

function startRebuildLocalApp(repo: RepoKind | null, initialStage = 'Preparing local update…'): void {
  setDialog({ kind: 'rebuilding', repo, stage: initialStage })
  const channel = new Channel<LocalRebuildEvent>()
  channel.onmessage = (event) => {
    if (event.event === 'stage') {
      setDialog({ kind: 'rebuilding', repo, stage: event.data.message })
    }
  }

  void commands
    .rebuildLocalApp(repo, channel)
    .then(async (needsRelaunch) => {
      if (needsRelaunch) {
        await relaunch()
      } else {
        setDialog(null)
      }
    })
    .catch((error: unknown) => {
      setDialog({ kind: 'rebuildError', repo, message: errorMessage(error) })
    })
}

export function Updater() {
  const { t, i18n } = useTranslation()
  const dialog = useUpdater((state) => state.dialog)
  const overview = useUpdater((state) => state.overview)
  const popup = useRef<HTMLDivElement>(null)
  const [copiedPath, setCopiedPath] = useState(false)
  const [availableTab, setAvailableTab] = useState<'notes' | 'changelog'>('notes')
  const [inlineChangelogRepo, setInlineChangelogRepo] = useState<RepoKind>('upstream')
  const [showInlineChangelog, setShowInlineChangelog] = useState(false)

  const availableReleaseRepo = dialog?.kind === 'available' ? dialog.release.repo : null
  const availableReleaseTag = dialog?.kind === 'available' ? dialog.release.tagName : null
  const latestDialogOverview = dialog?.kind === 'latest' ? dialog.overview : null

  // Reset inline Check-for-Updates view state whenever the dialog transitions.
  useEffect(() => {
    if (availableReleaseRepo && availableReleaseTag) {
      setAvailableTab('notes')
      setInlineChangelogRepo(availableReleaseRepo)
    } else if (latestDialogOverview) {
      setInlineChangelogRepo(defaultChangelogRepo(latestDialogOverview))
      setShowInlineChangelog(
        repoHasIncomingCommits(latestDialogOverview.fork) ||
          repoHasIncomingCommits(latestDialogOverview.upstream) ||
          latestDialogOverview.build.localAheadOfBuild,
      )
    }
  }, [availableReleaseRepo, availableReleaseTag, latestDialogOverview])

  // A dev build trails every release since its checkout, so only Help checks there.
  useEffect(() => {
    if (process.env.NODE_ENV !== 'development') void checkForUpdates(false)
  }, [])

  const latestOverview = dialog?.kind === 'latest' ? dialog.overview : null
  const forkIncoming = latestOverview ? repoHasIncomingCommits(latestOverview.fork) : false
  const upstreamIncoming = latestOverview ? repoHasIncomingCommits(latestOverview.upstream) : false
  const localAhead = Boolean(latestOverview?.build.localAheadOfBuild)
  const hasCommitUpdates = forkIncoming || upstreamIncoming || localAhead
  const syncRebuildRepo: RepoKind | null = forkIncoming
    ? 'fork'
    : upstreamIncoming
      ? 'upstream'
      : null
  const latestInstallableRelease = latestOverview
    ? latestOverview.fork.latestRelease?.installMethod
      ? latestOverview.fork.latestRelease
      : latestOverview.upstream.latestRelease?.installMethod
        ? latestOverview.upstream.latestRelease
        : null
    : null
  const localSyncWarning =
    dialog?.kind === 'localSynced' &&
    (dialog.result.status === 'skippedDirty' || dialog.result.status === 'conflict')

  return (
    <>
      {dialog && (
        <AlertDialog
          open
          onOpenChange={(open) => {
            const busy =
              dialog.kind === 'downloading' ||
              dialog.kind === 'checking' ||
              dialog.kind === 'localSyncing' ||
              dialog.kind === 'rebuilding'
            if (!open && !busy) {
              setDialog(null)
              setCopiedPath(false)
            }
          }}
        >
          {/* Focus starts on the dialog, not on the first link in the release notes. */}
          <AlertDialogContent
            ref={popup}
            initialFocus={dialog.kind === 'available' ? popup : true}
            className={cn(
              'flex max-h-[calc(100dvh-2rem)] w-[calc(100%-2rem)] flex-col overflow-hidden data-[size=default]:max-w-[calc(100%-2rem)]',
              dialog.kind === 'available' || dialog.kind === 'latest'
                ? 'data-[size=default]:sm:max-w-2xl'
                : 'data-[size=default]:sm:max-w-xl',
            )}
          >
            <AlertDialogHeader className='flex shrink-0 flex-row items-start gap-4 text-left'>
              <AlertDialogMedia className='mb-0 shrink-0'>
                {dialog.kind === 'checking' ||
                dialog.kind === 'localSyncing' ||
                dialog.kind === 'rebuilding' ? (
                  <LoaderCircle className='size-5 animate-spin' />
                ) : localSyncWarning ? (
                  <AlertTriangle className='size-5 text-amber-500' />
                ) : dialog.kind === 'latest' && hasCommitUpdates ? (
                  <Download className='size-5' />
                ) : dialog.kind === 'latest' ||
                  dialog.kind === 'downloaded' ||
                  dialog.kind === 'localSynced' ? (
                  <CircleCheck className='size-5' />
                ) : dialog.kind === 'error' ||
                  dialog.kind === 'checkError' ||
                  dialog.kind === 'rebuildError' ? (
                  <RefreshCw className='size-5' />
                ) : (
                  <Download className='size-5' />
                )}
              </AlertDialogMedia>
              <div className='min-w-0 space-y-0.5'>
                <AlertDialogTitle className='text-sm'>
                  {dialog.kind === 'checking'
                    ? t('updater.checking.title')
                    : dialog.kind === 'checkError'
                      ? t('updater.checkError.title')
                      : dialog.kind === 'downloaded'
                        ? t('updater.downloaded.title')
                        : dialog.kind === 'localSyncing'
                          ? t('updater.localSync.syncingTitle')
                          : dialog.kind === 'rebuilding'
                            ? t('updater.rebuild.title')
                            : dialog.kind === 'rebuildError'
                              ? t('updater.error.title')
                              : dialog.kind === 'localSynced'
                                ? dialog.result.status === 'skippedDirty'
                                  ? t('updater.localSync.skippedTitle')
                                  : dialog.result.status === 'conflict'
                                    ? t('updater.localSync.conflictTitle')
                                    : dialog.result.status === 'upToDate'
                                      ? t('updater.localSync.upToDateTitle')
                                      : t('updater.localSync.doneTitle')
                                : dialog.kind === 'latest' && hasCommitUpdates
                                  ? t('updater.commitsAvailable.title')
                                  : t(`updater.${dialog.kind}.title`)}
                </AlertDialogTitle>
                <AlertDialogDescription className='text-xs'>
                  {dialog.kind === 'latest' && hasCommitUpdates && latestOverview ? (
                    localAhead && !forkIncoming && !upstreamIncoming ? (
                      t('updater.commitsAvailable.localAheadDescription', {
                        local: latestOverview.build.localShortCommit ?? '',
                        current: latestOverview.build.shortCommit ?? dialog.version,
                      })
                    ) : (
                      t('updater.commitsAvailable.description', {
                        count:
                          (latestOverview.fork.commitCheck?.behindBy ?? 0) +
                          (latestOverview.upstream.commitCheck?.behindBy ?? 0),
                      })
                    )
                  ) : dialog.kind === 'latest' || dialog.kind === 'available' ? (
                    <Trans
                      i18n={i18n}
                      i18nKey={`updater.${dialog.kind}.description`}
                      values={{
                        version:
                          dialog.kind === 'latest'
                            ? dialog.version
                            : releaseVersionLabel(dialog.release),
                      }}
                      components={{ strong: <strong className='font-medium text-foreground' /> }}
                    />
                  ) : dialog.kind === 'downloading' ? (
                    dialog.stage === 'installing' ? (
                      t('updater.installing')
                    ) : (
                      t('updater.downloading.subtitle', {
                        version: releaseVersionLabel(dialog.release),
                      })
                    )
                  ) : dialog.kind === 'downloaded' ? (
                    t('updater.downloaded.description', {
                      version: releaseVersionLabel(dialog.release),
                    })
                  ) : dialog.kind === 'localSyncing' ? (
                    t('updater.localSync.syncingDescription', {
                      repo: t(`updater.repo.${dialog.repo}`),
                    })
                  ) : dialog.kind === 'rebuilding' ? (
                    dialog.stage
                  ) : dialog.kind === 'localSynced' ? (
                    dialog.result.summary
                  ) : dialog.kind === 'checking' ? (
                    t('updater.checking.description')
                  ) : dialog.kind === 'checkError' ? (
                    t('updater.checkError.description')
                  ) : (
                    t('updater.error.description')
                  )}
                </AlertDialogDescription>
              </div>
            </AlertDialogHeader>

            {dialog.kind === 'available' && (
              <>
                <div className='flex items-center justify-between gap-2'>
                  <div className='inline-flex items-center rounded-lg bg-muted p-[3px] text-[11px]'>
                    <button
                      type='button'
                      onClick={() => setAvailableTab('notes')}
                      className={cn(
                        'rounded-md px-2.5 py-1 font-medium transition-colors',
                        availableTab === 'notes'
                          ? 'bg-background text-foreground shadow-sm'
                          : 'text-muted-foreground hover:text-foreground',
                      )}
                    >
                      {t('versionHistory.releaseNotes')}
                    </button>
                    <button
                      type='button'
                      onClick={() => setAvailableTab('changelog')}
                      className={cn(
                        'inline-flex items-center gap-1 rounded-md px-2.5 py-1 font-medium transition-colors',
                        availableTab === 'changelog'
                          ? 'bg-background text-foreground shadow-sm'
                          : 'text-muted-foreground hover:text-foreground',
                      )}
                    >
                      <FileDiff className='size-3' />
                      {t('updater.fullChangelog')}
                    </button>
                  </div>
                  <Badge variant='outline' className='font-mono text-[10px]'>
                    {t(`updater.repo.${dialog.release.repo}`)} · {dialog.release.tagName}
                  </Badge>
                </div>

                {availableTab === 'notes' ? (
                  <ScrollArea
                    className='h-64 max-h-[40dvh] min-h-0 rounded-lg bg-muted/45'
                    viewportClassName='p-3'
                  >
                    {dialog.release.body ? (
                      <Markdown className='text-muted-foreground' onLinkClick={handleChangelogLink}>
                        {dialog.release.body}
                      </Markdown>
                    ) : (
                      <p className='text-xs leading-5 text-muted-foreground'>
                        {t('updater.noNotes')}
                      </p>
                    )}
                  </ScrollArea>
                ) : (
                  <ScrollArea
                    className='h-64 max-h-[40dvh] min-h-0 rounded-lg border border-border/70 bg-muted/25'
                    viewportClassName='p-3'
                  >
                    <FullChangelogPane
                      repo={dialog.release.repo}
                      baseRef={null}
                      headRef={dialog.release.tagName}
                      currentSha={dialog.overview.build.commit}
                      upstreamBaseSha={dialog.overview.build.upstreamBaseCommit}
                      onSelectCommit={(sha) => openCommitDetail(dialog.release.repo, sha)}
                    />
                  </ScrollArea>
                )}

                {dialog.release.repo === 'upstream' && (
                  <p className='rounded-lg border border-border/70 bg-muted/40 px-3 py-2 text-[11px] leading-4 text-muted-foreground'>
                    {t('updater.confirm.upstreamWarning')}
                  </p>
                )}
                {!dialog.overview.build.canInstallInApp && (
                  <p className='rounded-lg border border-border/70 bg-muted/40 px-3 py-2 text-[11px] leading-4 text-muted-foreground'>
                    {t('updater.devNotice')}
                  </p>
                )}
                <CommitStatusPair overview={dialog.overview} compact />
              </>
            )}

            {dialog.kind === 'latest' && dialog.overview && (
              <div className='flex min-h-0 flex-1 flex-col gap-2.5 overflow-hidden'>
                {dialog.overview.build.localAheadOfBuild &&
                  dialog.overview.build.localShortCommit && (
                    <div className='flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-500/35 bg-amber-500/10 px-3 py-2 text-[11px]'>
                      <span className='text-foreground'>
                        {t('updater.commitsAvailable.localMismatch', {
                          built: dialog.overview.build.shortCommit ?? dialog.version,
                          local: dialog.overview.build.localShortCommit,
                        })}
                      </span>
                      <Badge variant='outline' className='font-mono text-[10px]'>
                        {dialog.overview.build.shortCommit} →{' '}
                        {dialog.overview.build.localShortCommit}
                      </Badge>
                    </div>
                  )}

                <CommitStatusPair
                  overview={dialog.overview}
                  onOpenFullChangelog={(targetRepo) => {
                    setInlineChangelogRepo(targetRepo)
                    setShowInlineChangelog(true)
                  }}
                />

                <div className='flex min-h-0 flex-1 flex-col gap-2 overflow-hidden'>
                  <div className='flex flex-wrap items-center justify-between gap-2'>
                    <button
                      type='button'
                      onClick={() => setShowInlineChangelog((prev) => !prev)}
                      className='inline-flex items-center gap-1.5 text-xs font-medium text-foreground hover:text-primary'
                    >
                      {showInlineChangelog ? (
                        <ChevronDown className='size-3.5 text-muted-foreground' />
                      ) : (
                        <ChevronRight className='size-3.5 text-muted-foreground' />
                      )}
                      <FileDiff className='size-3.5 text-primary' />
                      {t('updater.fullChangelog')}
                    </button>
                    {showInlineChangelog && (
                      <div className='inline-flex items-center rounded-md bg-muted p-0.5 text-[10px]'>
                        {(['fork', 'upstream'] as const).map((candidateRepo) => (
                          <button
                            key={candidateRepo}
                            type='button'
                            onClick={() => setInlineChangelogRepo(candidateRepo)}
                            className={cn(
                              'rounded px-2 py-0.5 font-medium transition-colors',
                              inlineChangelogRepo === candidateRepo
                                ? 'bg-background text-foreground shadow-sm'
                                : 'text-muted-foreground hover:text-foreground',
                            )}
                          >
                            {t(`updater.repo.${candidateRepo}`)}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>

                  {showInlineChangelog && (
                    <ScrollArea
                      className='h-60 max-h-[38dvh] min-h-0 rounded-lg border border-border/75 bg-muted/25'
                      viewportClassName='p-3'
                    >
                      <FullChangelogPane
                        repo={inlineChangelogRepo}
                        baseRef={null}
                        headRef={null}
                        currentSha={dialog.overview.build.commit}
                        upstreamBaseSha={dialog.overview.build.upstreamBaseCommit}
                        onSelectCommit={(sha) => openCommitDetail(inlineChangelogRepo, sha)}
                      />
                    </ScrollArea>
                  )}
                </div>
              </div>
            )}

            {dialog.kind === 'downloaded' && (
              <div className='space-y-2 rounded-lg border border-border/70 bg-muted/40 p-3 text-xs'>
                <p className='font-mono text-[11px] break-all text-foreground'>
                  {dialog.savedPath}
                </p>
                <div className='flex items-center gap-2'>
                  <Button
                    type='button'
                    size='xs'
                    variant='outline'
                    onClick={() =>
                      void navigator.clipboard
                        .writeText(dialog.savedPath)
                        .then(() => setCopiedPath(true))
                    }
                  >
                    {copiedPath ? <Check className='size-3' /> : <Copy className='size-3' />}
                    {t(copiedPath ? 'common.copied' : 'common.copy')}
                  </Button>
                </div>
              </div>
            )}

            {dialog.kind === 'localSynced' && (
              <div className='space-y-1.5 rounded-lg border border-border/70 bg-muted/40 p-3 text-xs text-muted-foreground'>
                {dialog.result.previousCommit && dialog.result.newCommit && (
                  <p className='font-mono text-[11px] text-foreground'>
                    {dialog.result.previousCommit.slice(0, 7)} →{' '}
                    {dialog.result.newCommit.slice(0, 7)}
                    {dialog.result.remoteCommit &&
                      dialog.result.remoteCommit.slice(0, 7) !==
                        dialog.result.newCommit.slice(0, 7) && (
                        <span className='ml-2 text-muted-foreground'>
                          (remote {dialog.result.remoteCommit.slice(0, 7)})
                        </span>
                      )}
                  </p>
                )}
                {dialog.result.needsRebuild && <p>{t('updater.localSync.rebuildHint')}</p>}
              </div>
            )}

            {dialog.kind === 'rebuilding' && (
              <Progress value={null} locale={i18n.language} aria-label={t('updater.rebuild.title')}>
                <ProgressValue className='text-xs'>{() => '…'}</ProgressValue>
              </Progress>
            )}

            {dialog.kind === 'downloading' && (
              <Progress
                value={
                  dialog.stage === 'installing'
                    ? null
                    : dialog.total
                      ? Math.min(100, (dialog.downloaded / dialog.total) * 100)
                      : null
                }
                locale={i18n.language}
                aria-label={t('updater.downloading.title')}
              >
                <ProgressValue className='text-xs'>{(formatted) => formatted || '…'}</ProgressValue>
              </Progress>
            )}

            {(dialog.kind === 'error' ||
              dialog.kind === 'checkError' ||
              dialog.kind === 'rebuildError') && (
              <ScrollArea
                className='max-h-36'
                viewportClassName='text-xs leading-5 text-muted-foreground'
              >
                <p className='whitespace-pre-wrap'>{dialog.message}</p>
              </ScrollArea>
            )}

            {dialog.kind !== 'downloading' &&
              dialog.kind !== 'checking' &&
              dialog.kind !== 'localSyncing' &&
              dialog.kind !== 'rebuilding' && (
                <AlertDialogFooter className='m-0 shrink-0 flex-wrap items-center justify-between gap-2 border-0 bg-transparent p-0'>
                  {dialog.kind !== 'error' && dialog.kind !== 'rebuildError' && (
                    <div className='mr-auto flex items-center gap-1'>
                      <Button
                        type='button'
                        variant='ghost'
                        size='sm'
                        className='gap-1.5 text-xs'
                        onClick={() => {
                          setDialog(null)
                          openVersionHistory(
                            dialog.kind === 'available' ? dialog.release.repo : inlineChangelogRepo,
                          )
                        }}
                      >
                        <History className='size-3.5' />
                        {t('updater.versionHistory')}
                      </Button>
                      {dialog.kind === 'available' && (
                        <Button
                          type='button'
                          variant='ghost'
                          size='sm'
                          className='gap-1.5 text-xs'
                          onClick={() =>
                            setAvailableTab((prev) => (prev === 'notes' ? 'changelog' : 'notes'))
                          }
                        >
                          <FileDiff className='size-3.5' />
                          {availableTab === 'notes'
                            ? t('updater.fullChangelog')
                            : t('versionHistory.releaseNotes')}
                        </Button>
                      )}
                    </div>
                  )}
                  <AlertDialogCancel>
                    {dialog.kind === 'available' ? t('updater.later') : t('updater.close')}
                  </AlertDialogCancel>
                  {dialog.kind === 'available' &&
                    (dialog.overview.build.canInstallInApp && dialog.release.installMethod ? (
                      <AlertDialogAction onClick={() => startInstall(dialog.release)}>
                        {t('updater.update')}
                      </AlertDialogAction>
                    ) : dialog.release.asset ? (
                      <AlertDialogAction onClick={() => startDownloadAsset(dialog.release)}>
                        {t('updater.downloadInApp')}
                      </AlertDialogAction>
                    ) : (
                      <AlertDialogAction
                        onClick={() =>
                          openFullChangelog(dialog.release.repo, null, dialog.release.tagName)
                        }
                      >
                        {t('updater.fullChangelog')}
                      </AlertDialogAction>
                    ))}
                  {dialog.kind === 'latest' &&
                    latestOverview &&
                    (latestOverview.build.hasLocalGit && hasCommitUpdates ? (
                      <AlertDialogAction
                        onClick={() =>
                          startRebuildLocalApp(
                            syncRebuildRepo,
                            syncRebuildRepo
                              ? t('updater.rebuild.syncingStage')
                              : t('updater.rebuild.buildingStage'),
                          )
                        }
                      >
                        <Hammer className='size-3.5' />
                        {syncRebuildRepo
                          ? t('updater.rebuild.syncAndUpdate')
                          : t('updater.rebuild.rebuildAndRelaunch')}
                      </AlertDialogAction>
                    ) : latestOverview.build.canInstallInApp && latestInstallableRelease ? (
                      <AlertDialogAction onClick={() => startInstall(latestInstallableRelease)}>
                        <Download className='size-3.5' />
                        {t('updater.reinstallLatest', {
                          version: releaseVersionLabel(latestInstallableRelease),
                        })}
                      </AlertDialogAction>
                    ) : null)}
                  {dialog.kind === 'localSynced' && dialog.result.needsRebuild && (
                    <AlertDialogAction
                      onClick={() =>
                        startRebuildLocalApp(null, t('updater.rebuild.buildingStage'))
                      }
                    >
                      <Hammer className='size-3.5' />
                      {t('updater.rebuild.rebuildAndRelaunch')}
                    </AlertDialogAction>
                  )}
                  {dialog.kind === 'error' && (
                    <AlertDialogAction
                      onClick={() =>
                        dialog.mode === 'download'
                          ? startDownloadAsset(dialog.release)
                          : startInstall(dialog.release)
                      }
                    >
                      {t('updater.retry')}
                    </AlertDialogAction>
                  )}
                  {dialog.kind === 'rebuildError' && (
                    <AlertDialogAction
                      onClick={() =>
                        startRebuildLocalApp(dialog.repo, t('updater.rebuild.buildingStage'))
                      }
                    >
                      {t('updater.retry')}
                    </AlertDialogAction>
                  )}
                  {dialog.kind === 'checkError' && (
                    <AlertDialogAction onClick={() => void checkForUpdates(true)}>
                      {t('updater.retry')}
                    </AlertDialogAction>
                  )}
                </AlertDialogFooter>
              )}
          </AlertDialogContent>
        </AlertDialog>
      )}
      <VersionHistoryDialog overview={overview} />
    </>
  )
}

function CommitStatusBadge({ check }: { check: CommitCheck | null }) {
  const { t } = useTranslation()
  if (!check) return null
  switch (check.status) {
    case 'upToDate':
      return <Badge variant='secondary'>{t('updater.status.upToDate')}</Badge>
    case 'behind':
      return (
        <Badge variant='default'>
          {t('updater.status.behind', { count: check.behindBy ?? 1 })}
        </Badge>
      )
    case 'ahead':
      return (
        <Badge variant='outline'>{t('updater.status.ahead', { count: check.aheadBy ?? 1 })}</Badge>
      )
    case 'diverged':
      return (
        <Badge variant='outline'>
          {t('updater.status.diverged', {
            behind: check.behindBy ?? 0,
            ahead: check.aheadBy ?? 0,
          })}
        </Badge>
      )
    case 'unknown':
      return <Badge variant='outline'>{t('updater.status.unknown')}</Badge>
  }
}

function CommitStatusPair({
  overview,
  compact = false,
  onOpenFullChangelog,
}: {
  overview: UpdateOverview
  compact?: boolean
  onOpenFullChangelog?: (repo: RepoKind) => void
}) {
  return (
    <div className={cn('grid gap-2', compact ? 'sm:grid-cols-2' : 'grid-cols-1 sm:grid-cols-2')}>
      <RepoStatusCard
        info={overview.fork}
        hasLocalGit={overview.build.hasLocalGit}
        compact={compact}
        onOpenFullChangelog={onOpenFullChangelog}
      />
      <RepoStatusCard
        info={overview.upstream}
        hasLocalGit={overview.build.hasLocalGit}
        compact={compact}
        onOpenFullChangelog={onOpenFullChangelog}
      />
    </div>
  )
}

function RepoStatusCard({
  info,
  hasLocalGit,
  compact,
  onOpenFullChangelog,
}: {
  info: RepoUpdateInfo
  hasLocalGit: boolean
  compact: boolean
  onOpenFullChangelog?: (repo: RepoKind) => void
}) {
  const { t, i18n } = useTranslation()
  const latest = info.commitCheck?.latest ?? null
  const canSyncLocal = hasLocalGit && repoHasIncomingCommits(info)
  return (
    <div className='flex min-w-0 flex-col gap-1.5 rounded-lg border border-border/75 bg-muted/35 p-2.5 text-[11px]'>
      <div className='flex flex-wrap items-center justify-between gap-1.5'>
        <div className='flex min-w-0 items-center gap-1.5'>
          <GitBranch className='size-3 shrink-0 text-muted-foreground' />
          <span className='font-medium text-foreground'>{t(`updater.repo.${info.repo}`)}</span>
          <span className='truncate text-[10px] text-muted-foreground'>{info.branch}</span>
        </div>
        <div className='flex flex-wrap items-center gap-1'>
          {info.latestRelease && (
            <Badge variant='outline' className='font-mono'>
              v{releaseVersionLabel(info.latestRelease).replace(/^v/i, '')}
            </Badge>
          )}
          <CommitStatusBadge check={info.commitCheck} />
        </div>
      </div>

      {latest ? (
        <div className='min-w-0 space-y-1'>
          <div className='flex items-center gap-1.5'>
            <button
              type='button'
              className='inline-flex shrink-0 items-center gap-1 rounded bg-background/80 px-1.5 py-0.5 font-mono text-[10px] text-foreground ring-1 ring-border/70 hover:bg-accent'
              onClick={() => openCommitDetail(info.repo, latest.sha)}
            >
              <GitCommitHorizontal className='size-2.5' />
              {latest.shortSha}
            </button>
            <span className='min-w-0 flex-1 truncate text-foreground'>{latest.message}</span>
          </div>
          {!compact && (
            <div className='flex flex-wrap items-center justify-between gap-1 text-[10px] text-muted-foreground'>
              <span className='truncate'>
                {[latest.author, formatDate(latest.date, i18n.language, false)]
                  .filter(Boolean)
                  .join(' · ')}
              </span>
              <div className='flex items-center gap-2'>
                {canSyncLocal && (
                  <button
                    type='button'
                    className='inline-flex items-center gap-1 font-medium text-primary hover:underline'
                    onClick={() => startSyncLocalRepo(info.repo)}
                  >
                    <RefreshCw className='size-2.5' />
                    {t('updater.localSync.action')}
                  </button>
                )}
                {info.commitCheck && (
                  <button
                    type='button'
                    className='inline-flex items-center gap-1 font-medium text-primary hover:underline'
                    onClick={() =>
                      onOpenFullChangelog
                        ? onOpenFullChangelog(info.repo)
                        : openFullChangelog(info.repo)
                    }
                  >
                    <FileDiff className='size-2.5' />
                    {t('updater.fullChangelog')}
                  </button>
                )}
              </div>
            </div>
          )}
        </div>
      ) : (
        <p className='text-[10px] text-muted-foreground'>{info.error ?? t('updater.noReleases')}</p>
      )}
    </div>
  )
}

function VersionHistoryDialog({ overview }: { overview: UpdateOverview | null }) {
  const { t, i18n } = useTranslation()
  const open = useUpdater((state) => state.historyOpen)
  const repo = useUpdater((state) => state.historyRepo)
  const section = useUpdater((state) => state.historySection)
  const loading = useUpdater((state) => state.historyLoading)
  const error = useUpdater((state) => state.historyError)
  const changelogTarget = useUpdater((state) => state.changelogTarget)
  const selectedCommit = useUpdater((state) => state.selectedCommit)
  const expandedReleaseTag = useUpdater((state) => state.expandedReleaseTag)

  const [expandedTag, setExpandedTag] = useState<string | null>(null)
  const [extraReleases, setExtraReleases] = useState<Record<RepoKind, ReleaseEntry[]>>({
    fork: [],
    upstream: [],
  })
  const [releasePages, setReleasePages] = useState<Record<RepoKind, number>>({
    fork: 1,
    upstream: 1,
  })
  const [hasMoreReleases, setHasMoreReleases] = useState<Record<RepoKind, boolean>>({
    fork: true,
    upstream: true,
  })
  const [loadingMoreReleases, setLoadingMoreReleases] = useState(false)

  const [extraCommits, setExtraCommits] = useState<Record<RepoKind, CommitInfo[]>>({
    fork: [],
    upstream: [],
  })
  const [commitPages, setCommitPages] = useState<Record<RepoKind, number>>({
    fork: 1,
    upstream: 1,
  })
  const [hasMoreCommits, setHasMoreCommits] = useState<Record<RepoKind, boolean>>({
    fork: true,
    upstream: true,
  })
  const [loadingMoreCommits, setLoadingMoreCommits] = useState(false)

  const currentRepo = overview ? (repo === 'fork' ? overview.fork : overview.upstream) : null
  const mergedReleases = currentRepo
    ? mergeUniqueBy([...currentRepo.releases, ...extraReleases[repo]], (item) => item.tagName)
    : []
  const mergedCommits = currentRepo
    ? mergeUniqueBy(
        [...(currentRepo.commitCheck?.recentCommits ?? []), ...extraCommits[repo]],
        (item) => item.sha,
      )
    : []
  const firstTag = mergedReleases[0]?.tagName ?? null

  useEffect(() => {
    if (expandedReleaseTag) {
      setExpandedTag(expandedReleaseTag)
    } else {
      setExpandedTag(firstTag)
    }
  }, [repo, firstTag, expandedReleaseTag])

  const loadMoreReleases = async () => {
    const nextPage = releasePages[repo] + 1
    setLoadingMoreReleases(true)
    try {
      const more = await commands.loadMoreReleases(repo, nextPage)
      setReleasePages((prev) => ({ ...prev, [repo]: nextPage }))
      if (more.length === 0) {
        setHasMoreReleases((prev) => ({ ...prev, [repo]: false }))
      } else {
        setExtraReleases((prev) => ({ ...prev, [repo]: [...prev[repo], ...more] }))
        if (more.length < 20) setHasMoreReleases((prev) => ({ ...prev, [repo]: false }))
      }
    } finally {
      setLoadingMoreReleases(false)
    }
  }

  const loadMoreCommits = async () => {
    const nextPage = commitPages[repo] + 1
    setLoadingMoreCommits(true)
    try {
      const more = await commands.loadMoreCommits(repo, nextPage)
      setCommitPages((prev) => ({ ...prev, [repo]: nextPage }))
      if (more.length === 0) {
        setHasMoreCommits((prev) => ({ ...prev, [repo]: false }))
      } else {
        setExtraCommits((prev) => ({ ...prev, [repo]: [...prev[repo], ...more] }))
        if (more.length < 30) setHasMoreCommits((prev) => ({ ...prev, [repo]: false }))
      }
    } finally {
      setLoadingMoreCommits(false)
    }
  }

  return (
    <Dialog
      open={open}
      onOpenChange={(next) =>
        useUpdater.setState({ historyOpen: next, ...(!next ? { selectedCommit: null } : {}) })
      }
    >
      <DialogContent className='flex h-[min(86dvh,760px)] max-h-[88dvh] w-[calc(100%-2rem)] flex-col gap-0 overflow-hidden p-0 sm:max-w-3xl'>
        <div className='flex shrink-0 items-start justify-between gap-4 border-b border-border/80 px-5 py-4 pr-11'>
          <DialogHeader className='min-w-0 gap-1'>
            <DialogTitle className='flex items-center gap-2 text-sm font-semibold'>
              <History className='size-4 text-primary' />
              {t('versionHistory.title')}
            </DialogTitle>
            <DialogDescription className='text-xs'>
              {t('versionHistory.description')}
            </DialogDescription>
          </DialogHeader>
          <div className='flex items-center gap-1.5'>
            {overview?.build.hasLocalGit && (
              <Button
                type='button'
                size='xs'
                variant='outline'
                onClick={() => {
                  useUpdater.setState({ historyOpen: false })
                  startSyncLocalRepo(repo)
                }}
              >
                <RefreshCw className='size-3' />
                {t('updater.localSync.action')}
              </Button>
            )}
            <Button
              type='button'
              size='icon-sm'
              variant='outline'
              aria-label={t('versionHistory.refresh')}
              disabled={loading}
              onClick={() => void refreshUpdateOverview(true).catch(() => undefined)}
            >
              <RefreshCw className={cn('size-3.5', loading && 'animate-spin')} />
            </Button>
          </div>
        </div>

        <div className='flex min-h-0 flex-1 flex-col gap-3 p-5'>
          {overview && (
            <>
              <div className='flex flex-wrap items-center gap-2 rounded-lg border border-border/75 bg-muted/40 px-3 py-2 text-[11px]'>
                <span className='font-medium text-muted-foreground'>
                  {t('versionHistory.currentBuild')}
                </span>
                <Badge variant='secondary'>v{overview.build.version}</Badge>
                {overview.build.branch && <Badge variant='outline'>{overview.build.branch}</Badge>}
                {overview.build.shortCommit && (
                  <Badge variant='outline' className='font-mono'>
                    {overview.build.shortCommit}
                    {overview.build.dirty ? '*' : ''}
                  </Badge>
                )}
                {overview.build.localAheadOfBuild && overview.build.localShortCommit && (
                  <Badge variant='default' className='font-mono'>
                    {t('versionHistory.localCheckout', {
                      commit: overview.build.localShortCommit,
                    })}
                  </Badge>
                )}
                {overview.build.localAheadOfBuild && (
                  <Button
                    type='button'
                    size='xs'
                    variant='outline'
                    className='h-5 gap-1 px-1.5 text-[10px]'
                    onClick={() => {
                      useUpdater.setState({ historyOpen: false })
                      startRebuildLocalApp(null, t('updater.rebuild.buildingStage'))
                    }}
                  >
                    <Hammer className='size-2.5' />
                    {t('updater.rebuild.rebuildAndRelaunch')}
                  </Button>
                )}
                {overview.build.commitDate && (
                  <span className='ml-auto text-[10px] text-muted-foreground'>
                    {formatDate(overview.build.commitDate, i18n.language)}
                  </span>
                )}
              </div>

              <CommitStatusPair overview={overview} />
            </>
          )}

          {loading && !overview && (
            <div className='flex flex-1 items-center justify-center gap-2 py-12 text-xs text-muted-foreground'>
              <LoaderCircle className='size-4 animate-spin text-primary' />
              {t('common.loading')}
            </div>
          )}

          {error && !overview && (
            <div className='flex flex-col items-center gap-3 rounded-xl border border-border/75 bg-muted/35 p-6 text-center'>
              <p className='text-xs text-destructive'>{error}</p>
              <Button
                size='sm'
                variant='outline'
                onClick={() => void refreshUpdateOverview(true).catch(() => undefined)}
              >
                {t('updater.retry')}
              </Button>
            </div>
          )}

          {selectedCommit ? (
            <CommitDetailPane
              request={selectedCommit}
              onBack={() => useUpdater.setState({ selectedCommit: null })}
            />
          ) : (
            overview &&
            currentRepo && (
              <Tabs
                value={repo}
                onValueChange={(next) =>
                  useUpdater.setState({
                    historyRepo: next as RepoKind,
                    changelogTarget: null,
                    expandedReleaseTag: null,
                  })
                }
                className='flex min-h-0 flex-1 flex-col gap-3'
              >
                <div className='flex flex-wrap items-center justify-between gap-2'>
                  <TabsList>
                    <TabsTrigger value='fork' className='text-xs'>
                      {t('updater.repo.fork')} ({overview.fork.slug})
                    </TabsTrigger>
                    <TabsTrigger value='upstream' className='text-xs'>
                      {t('updater.repo.upstream')} ({overview.upstream.slug})
                    </TabsTrigger>
                  </TabsList>

                  <div className='inline-flex items-center rounded-lg bg-muted p-[3px]'>
                    <button
                      type='button'
                      onClick={() => useUpdater.setState({ historySection: 'changelog' })}
                      className={cn(
                        'rounded-md px-2.5 py-1 text-xs font-medium transition-colors',
                        section === 'changelog'
                          ? 'bg-background text-foreground shadow-sm'
                          : 'text-muted-foreground hover:text-foreground',
                      )}
                    >
                      {t('versionHistory.changelog')}
                    </button>
                    <button
                      type='button'
                      onClick={() => useUpdater.setState({ historySection: 'releases' })}
                      className={cn(
                        'rounded-md px-2.5 py-1 text-xs font-medium transition-colors',
                        section === 'releases'
                          ? 'bg-background text-foreground shadow-sm'
                          : 'text-muted-foreground hover:text-foreground',
                      )}
                    >
                      {t('versionHistory.releases')} ({mergedReleases.length})
                    </button>
                    <button
                      type='button'
                      onClick={() => useUpdater.setState({ historySection: 'commits' })}
                      className={cn(
                        'rounded-md px-2.5 py-1 text-xs font-medium transition-colors',
                        section === 'commits'
                          ? 'bg-background text-foreground shadow-sm'
                          : 'text-muted-foreground hover:text-foreground',
                      )}
                    >
                      {t('versionHistory.commits')} ({mergedCommits.length})
                    </button>
                  </div>
                </div>

                {currentRepo.error && (
                  <p className='rounded-lg border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-destructive'>
                    {currentRepo.error}
                  </p>
                )}

                <TabsContent value={repo} className='flex min-h-0 flex-1 flex-col overflow-hidden'>
                  <ScrollArea className='min-h-0 flex-1' viewportClassName='pr-3'>
                    {section === 'changelog' ? (
                      <FullChangelogPane
                        repo={repo}
                        baseRef={changelogTarget?.repo === repo ? changelogTarget.baseRef : null}
                        headRef={changelogTarget?.repo === repo ? changelogTarget.headRef : null}
                        currentSha={overview.build.commit}
                        upstreamBaseSha={overview.build.upstreamBaseCommit}
                        onSelectCommit={(sha) =>
                          useUpdater.setState({ selectedCommit: { repo, sha } })
                        }
                      />
                    ) : section === 'releases' ? (
                      mergedReleases.length > 0 ? (
                        <div className='space-y-2.5'>
                          {mergedReleases.map((release, index) => (
                            <ReleaseCard
                              key={release.tagName}
                              release={release}
                              isLatest={index === 0}
                              canInstallInApp={overview.build.canInstallInApp}
                              expanded={expandedTag === release.tagName}
                              onToggle={() =>
                                setExpandedTag((current) =>
                                  current === release.tagName ? null : release.tagName,
                                )
                              }
                              onInstall={() => {
                                useUpdater.setState({ historyOpen: false })
                                startInstall(release)
                              }}
                              onDownloadInApp={() => {
                                useUpdater.setState({ historyOpen: false })
                                startDownloadAsset(release)
                              }}
                              onViewChangelog={() =>
                                useUpdater.setState({
                                  historySection: 'changelog',
                                  changelogTarget: {
                                    repo: release.repo,
                                    baseRef: null,
                                    headRef: release.tagName,
                                  },
                                })
                              }
                            />
                          ))}
                          {hasMoreReleases[repo] && mergedReleases.length >= 20 && (
                            <div className='flex justify-center pt-1'>
                              <Button
                                type='button'
                                size='xs'
                                variant='outline'
                                disabled={loadingMoreReleases}
                                onClick={() => void loadMoreReleases()}
                              >
                                {loadingMoreReleases && (
                                  <LoaderCircle className='size-3 animate-spin' />
                                )}
                                {t('versionHistory.loadMore')}
                              </Button>
                            </div>
                          )}
                        </div>
                      ) : (
                        <div className='flex flex-col items-center justify-center gap-3 rounded-xl border border-dashed border-border/80 bg-muted/25 px-6 py-10 text-center'>
                          <p className='text-xs text-muted-foreground'>
                            {t('versionHistory.emptyReleases')}
                          </p>
                          <div className='flex items-center gap-2'>
                            <Button
                              size='sm'
                              variant='outline'
                              onClick={() => useUpdater.setState({ historySection: 'commits' })}
                            >
                              {t('versionHistory.viewCommits')}
                            </Button>
                            <Button
                              size='sm'
                              variant='outline'
                              onClick={() => useUpdater.setState({ historySection: 'changelog' })}
                            >
                              {t('updater.fullChangelog')}
                            </Button>
                          </div>
                        </div>
                      )
                    ) : (
                      <div className='space-y-2.5'>
                        <CommitList
                          commits={mergedCommits}
                          currentSha={overview.build.commit}
                          upstreamBaseSha={overview.build.upstreamBaseCommit}
                          onSelectCommit={(sha) =>
                            useUpdater.setState({ selectedCommit: { repo, sha } })
                          }
                        />
                        {hasMoreCommits[repo] && mergedCommits.length >= 20 && (
                          <div className='flex justify-center pt-1'>
                            <Button
                              type='button'
                              size='xs'
                              variant='outline'
                              disabled={loadingMoreCommits}
                              onClick={() => void loadMoreCommits()}
                            >
                              {loadingMoreCommits && (
                                <LoaderCircle className='size-3 animate-spin' />
                              )}
                              {t('versionHistory.loadMore')}
                            </Button>
                          </div>
                        )}
                      </div>
                    )}
                  </ScrollArea>
                </TabsContent>
              </Tabs>
            )
          )}
        </div>
      </DialogContent>
    </Dialog>
  )
}

function FullChangelogPane({
  repo,
  baseRef,
  headRef,
  currentSha,
  upstreamBaseSha,
  onSelectCommit,
}: {
  repo: RepoKind
  baseRef: string | null
  headRef: string | null
  currentSha: string | null
  upstreamBaseSha: string | null
  onSelectCommit: (sha: string) => void
}) {
  const { t, i18n } = useTranslation()
  const [data, setData] = useState<ChangelogDetails | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [subTab, setSubTab] = useState<'releases' | 'commits' | 'files'>('releases')

  useEffect(() => {
    let active = true
    setLoading(true)
    setError(null)
    commands
      .getUpdateChangelog(repo, baseRef, headRef)
      .then((result) => {
        if (!active) return
        setData(result)
        setSubTab(
          result.releases.length > 0 ? 'releases' : result.commits.length > 0 ? 'commits' : 'files',
        )
        setLoading(false)
      })
      .catch((err: unknown) => {
        if (!active) return
        setError(errorMessage(err))
        setLoading(false)
      })
    return () => {
      active = false
    }
  }, [repo, baseRef, headRef])

  if (loading) {
    return (
      <div className='flex items-center justify-center gap-2 py-12 text-xs text-muted-foreground'>
        <LoaderCircle className='size-4 animate-spin text-primary' />
        {t('versionHistory.loadingChangelog')}
      </div>
    )
  }

  if (error || !data) {
    return (
      <div className='rounded-xl border border-destructive/30 bg-destructive/10 p-4 text-xs text-destructive'>
        {error ?? t('versionHistory.changelogUnavailable')}
      </div>
    )
  }

  const totalAdds = data.files.reduce((sum, f) => sum + f.additions, 0)
  const totalDels = data.files.reduce((sum, f) => sum + f.deletions, 0)

  return (
    <div className='space-y-3'>
      <div className='flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border/75 bg-muted/35 px-3 py-2 text-[11px]'>
        <div className='flex flex-wrap items-center gap-1.5 font-mono text-[10px]'>
          <Badge variant='outline'>{data.baseRef.slice(0, 12)}</Badge>
          <span className='text-muted-foreground'>→</span>
          <Badge variant='secondary'>{data.headRef.slice(0, 12)}</Badge>
          <span className='font-sans text-muted-foreground'>
            · {t('versionHistory.commitsCount', { count: data.totalCommits })}
          </span>
          {data.files.length > 0 && (
            <span className='font-sans text-muted-foreground'>
              · {t('versionHistory.filesChanged', { count: data.files.length })}{' '}
              <span className='font-mono text-emerald-500'>+{totalAdds}</span>{' '}
              <span className='font-mono text-rose-500'>-{totalDels}</span>
            </span>
          )}
        </div>

        <div className='inline-flex items-center rounded-md bg-background/80 p-0.5 text-[10px] ring-1 ring-border/60'>
          <button
            type='button'
            onClick={() => setSubTab('releases')}
            className={cn(
              'rounded px-2 py-0.5 font-medium transition-colors',
              subTab === 'releases'
                ? 'bg-primary/15 text-primary'
                : 'text-muted-foreground hover:text-foreground',
            )}
          >
            {t('versionHistory.releases')} ({data.releases.length})
          </button>
          <button
            type='button'
            onClick={() => setSubTab('commits')}
            className={cn(
              'rounded px-2 py-0.5 font-medium transition-colors',
              subTab === 'commits'
                ? 'bg-primary/15 text-primary'
                : 'text-muted-foreground hover:text-foreground',
            )}
          >
            {t('versionHistory.commits')} ({data.commits.length})
          </button>
          <button
            type='button'
            onClick={() => setSubTab('files')}
            className={cn(
              'rounded px-2 py-0.5 font-medium transition-colors',
              subTab === 'files'
                ? 'bg-primary/15 text-primary'
                : 'text-muted-foreground hover:text-foreground',
            )}
          >
            {t('versionHistory.files')} ({data.files.length})
          </button>
        </div>
      </div>

      {subTab === 'releases' &&
        (data.releases.length === 0 ? (
          <p className='py-8 text-center text-xs text-muted-foreground'>
            {t('versionHistory.emptyReleases')}
          </p>
        ) : (
          <div className='space-y-2.5'>
            {data.releases.map((release) => (
              <div
                key={release.tagName}
                className='rounded-xl border border-border/80 bg-muted/25 p-3'
              >
                <div className='mb-2 flex flex-wrap items-center justify-between gap-2'>
                  <div className='flex items-center gap-2'>
                    <span className='text-xs font-semibold text-foreground'>{release.name}</span>
                    {release.tagName !== release.name && (
                      <span className='font-mono text-[10px] text-muted-foreground'>
                        {release.tagName}
                      </span>
                    )}
                  </div>
                  {release.publishedAt && (
                    <span className='text-[10px] text-muted-foreground'>
                      {formatDate(release.publishedAt, i18n.language)}
                    </span>
                  )}
                </div>
                {release.body ? (
                  <Markdown className='text-muted-foreground' onLinkClick={handleChangelogLink}>
                    {release.body}
                  </Markdown>
                ) : (
                  <p className='text-xs text-muted-foreground'>{t('updater.noNotes')}</p>
                )}
              </div>
            ))}
          </div>
        ))}

      {subTab === 'commits' && (
        <CommitList
          commits={data.commits}
          currentSha={currentSha}
          upstreamBaseSha={upstreamBaseSha}
          onSelectCommit={onSelectCommit}
        />
      )}

      {subTab === 'files' && <DiffFileList files={data.files} truncated={data.truncated} />}
    </div>
  )
}

function CommitDetailPane({
  request,
  onBack,
}: {
  request: CommitDetailRequest
  onBack: () => void
}) {
  const { t, i18n } = useTranslation()
  const [detail, setDetail] = useState<CommitDetail | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [copiedSha, setCopiedSha] = useState(false)

  useEffect(() => {
    let active = true
    setLoading(true)
    setError(null)
    commands
      .getCommitDetail(request.repo, request.sha)
      .then((res) => {
        if (!active) return
        setDetail(res)
        setLoading(false)
      })
      .catch((err: unknown) => {
        if (!active) return
        setError(errorMessage(err))
        setLoading(false)
      })
    return () => {
      active = false
    }
  }, [request.repo, request.sha])

  return (
    <div className='flex min-h-0 flex-1 flex-col gap-3'>
      <div className='flex items-center justify-between gap-2'>
        <Button type='button' size='xs' variant='ghost' className='gap-1' onClick={onBack}>
          <ArrowLeft className='size-3.5' />
          {t('versionHistory.backToHistory')}
        </Button>
        {detail && (
          <div className='flex items-center gap-1.5 text-[11px]'>
            <Badge variant='outline' className='font-mono'>
              {detail.commit.shortSha}
            </Badge>
            <Button
              type='button'
              size='icon-xs'
              variant='ghost'
              aria-label={t('common.copy')}
              onClick={() =>
                void navigator.clipboard.writeText(detail.commit.sha).then(() => setCopiedSha(true))
              }
            >
              {copiedSha ? <Check className='size-3' /> : <Copy className='size-3' />}
            </Button>
          </div>
        )}
      </div>

      {loading ? (
        <div className='flex items-center justify-center gap-2 py-12 text-xs text-muted-foreground'>
          <LoaderCircle className='size-4 animate-spin text-primary' />
          {t('common.loading')}
        </div>
      ) : error || !detail ? (
        <div className='rounded-xl border border-destructive/30 bg-destructive/10 p-4 text-xs text-destructive'>
          {error ?? t('versionHistory.changelogUnavailable')}
        </div>
      ) : (
        <ScrollArea className='min-h-0 flex-1' viewportClassName='pr-3'>
          <div className='space-y-3'>
            <div className='rounded-xl border border-border/80 bg-muted/30 p-3'>
              <p className='text-xs font-semibold text-foreground'>{detail.commit.message}</p>
              <p className='mt-1 text-[10px] text-muted-foreground'>
                {[detail.commit.author, formatDate(detail.commit.date, i18n.language)]
                  .filter(Boolean)
                  .join(' · ')}
              </p>
              {detail.commit.body && (
                <p className='mt-2 border-t border-border/50 pt-2 text-[11px] whitespace-pre-wrap text-muted-foreground'>
                  {detail.commit.body}
                </p>
              )}
              <div className='mt-2 flex flex-wrap items-center gap-2 text-[10px] text-muted-foreground'>
                <span>{t('versionHistory.filesChanged', { count: detail.files.length })}</span>
                <span className='font-mono text-emerald-500'>+{detail.additions}</span>
                <span className='font-mono text-rose-500'>-{detail.deletions}</span>
              </div>
            </div>

            <DiffFileList files={detail.files} truncated={detail.truncated} defaultExpandAll />
          </div>
        </ScrollArea>
      )}
    </div>
  )
}

function DiffFileList({
  files,
  truncated,
  defaultExpandAll = false,
}: {
  files: DiffFile[]
  truncated: boolean
  defaultExpandAll?: boolean
}) {
  const { t } = useTranslation()
  const [expanded, setExpanded] = useState<Record<string, boolean>>(() => {
    const initial: Record<string, boolean> = {}
    if (defaultExpandAll || files.length <= 5) {
      for (const file of files.slice(0, 10)) initial[file.filename] = true
    }
    return initial
  })

  if (files.length === 0) {
    return (
      <p className='py-8 text-center text-xs text-muted-foreground'>
        {t('versionHistory.noFileChanges')}
      </p>
    )
  }

  return (
    <div className='space-y-2'>
      {files.map((file) => {
        const isOpen = Boolean(expanded[file.filename])
        return (
          <div
            key={file.filename}
            className='overflow-hidden rounded-lg border border-border/75 bg-muted/20'
          >
            <button
              type='button'
              onClick={() =>
                setExpanded((prev) => ({ ...prev, [file.filename]: !prev[file.filename] }))
              }
              className='flex w-full items-center gap-2 px-2.5 py-1.5 text-left text-[11px] hover:bg-muted/40'
            >
              {isOpen ? (
                <ChevronDown className='size-3 shrink-0 text-muted-foreground' />
              ) : (
                <ChevronRight className='size-3 shrink-0 text-muted-foreground' />
              )}
              <FileCode2 className='size-3 shrink-0 text-muted-foreground' />
              <span className='min-w-0 flex-1 truncate font-mono text-[10px] text-foreground'>
                {file.previousFilename
                  ? `${file.previousFilename} → ${file.filename}`
                  : file.filename}
              </span>
              <Badge variant='outline' className='shrink-0 px-1.5 py-0 text-[9px]'>
                {file.status}
              </Badge>
              <span className='shrink-0 font-mono text-[10px] text-emerald-500 tabular-nums'>
                +{file.additions}
              </span>
              <span className='shrink-0 font-mono text-[10px] text-rose-500 tabular-nums'>
                -{file.deletions}
              </span>
            </button>
            {isOpen && (
              <div className='border-t border-border/60 bg-background/80'>
                {file.patch ? (
                  <pre className='max-h-72 overflow-auto p-2 font-mono text-[10px] leading-4'>
                    {file.patch.split('\n').map((line, idx) => (
                      <div
                        key={idx}
                        className={cn(
                          'px-1 whitespace-pre',
                          line.startsWith('+') && !line.startsWith('+++')
                            ? 'bg-emerald-500/12 text-emerald-600 dark:text-emerald-400'
                            : line.startsWith('-') && !line.startsWith('---')
                              ? 'bg-rose-500/12 text-rose-600 dark:text-rose-400'
                              : line.startsWith('@@')
                                ? 'bg-primary/10 text-primary'
                                : 'text-muted-foreground',
                        )}
                      >
                        {line || ' '}
                      </div>
                    ))}
                  </pre>
                ) : (
                  <p className='px-3 py-2 text-[10px] text-muted-foreground'>
                    {t('versionHistory.diffUnavailable')}
                  </p>
                )}
              </div>
            )}
          </div>
        )
      })}
      {truncated && (
        <p className='text-center text-[10px] text-muted-foreground'>
          {t('versionHistory.diffTruncated')}
        </p>
      )}
    </div>
  )
}

function ReleaseCard({
  release,
  isLatest,
  canInstallInApp,
  expanded,
  onToggle,
  onInstall,
  onDownloadInApp,
  onViewChangelog,
}: {
  release: ReleaseEntry
  isLatest: boolean
  canInstallInApp: boolean
  expanded: boolean
  onToggle: () => void
  onInstall: () => void
  onDownloadInApp: () => void
  onViewChangelog: () => void
}) {
  const { t, i18n } = useTranslation()
  return (
    <div className='rounded-xl border border-border/80 bg-muted/30 p-3'>
      <div className='flex flex-wrap items-start justify-between gap-2'>
        <div className='min-w-0 space-y-1'>
          <div className='flex flex-wrap items-center gap-1.5'>
            <span className='text-xs font-semibold text-foreground'>{release.name}</span>
            {release.tagName !== release.name && (
              <span className='font-mono text-[10px] text-muted-foreground'>{release.tagName}</span>
            )}
            {release.isCurrent && <Badge variant='secondary'>{t('versionHistory.current')}</Badge>}
            {isLatest && <Badge variant='outline'>{t('versionHistory.latest')}</Badge>}
            {release.prerelease && (
              <Badge variant='outline'>{t('versionHistory.prerelease')}</Badge>
            )}
          </div>
          <div className='flex flex-wrap items-center gap-2 text-[10px] text-muted-foreground'>
            {release.publishedAt && <span>{formatDate(release.publishedAt, i18n.language)}</span>}
            {release.targetCommitish && (
              <span className='font-mono'>{release.targetCommitish.slice(0, 7)}</span>
            )}
            {release.asset && (
              <span>
                {release.asset.name} ({formatMegabytes(release.asset.size, i18n.language)})
              </span>
            )}
          </div>
        </div>

        <div className='flex shrink-0 items-center gap-1.5'>
          <Button
            type='button'
            size='xs'
            variant='ghost'
            onClick={onViewChangelog}
            title={t('updater.fullChangelog')}
          >
            <FileDiff className='size-3' />
            {t('versionHistory.changelog')}
          </Button>
          <Button
            type='button'
            size='xs'
            variant='ghost'
            onClick={onToggle}
            aria-expanded={expanded}
          >
            {t('versionHistory.releaseNotes')}
            <ChevronDown className={cn('size-3 transition-transform', expanded && 'rotate-180')} />
          </Button>
          {canInstallInApp && release.installMethod ? (
            <Button
              type='button'
              size='xs'
              variant={release.isUpdateCandidate ? 'default' : 'outline'}
              onClick={onInstall}
            >
              {release.isUpdateCandidate
                ? t('updater.update')
                : release.isCurrent
                  ? t('versionHistory.reinstall')
                  : t('versionHistory.install')}
            </Button>
          ) : release.asset ? (
            <Button
              type='button'
              size='xs'
              variant={release.isUpdateCandidate ? 'default' : 'outline'}
              onClick={onDownloadInApp}
            >
              <Download className='size-3' />
              {t('versionHistory.download')}
            </Button>
          ) : null}
          <Button
            type='button'
            size='icon-xs'
            variant='ghost'
            aria-label={t('versionHistory.openOnGitHub')}
            onClick={() => void openUrl(release.htmlUrl).catch(() => undefined)}
          >
            <ExternalLink className='size-3' />
          </Button>
        </div>
      </div>

      {expanded && (
        <div className='mt-3 rounded-lg bg-background/60 p-3'>
          {release.body ? (
            <Markdown className='text-muted-foreground' onLinkClick={handleChangelogLink}>
              {release.body}
            </Markdown>
          ) : (
            <p className='text-xs text-muted-foreground'>{t('updater.noNotes')}</p>
          )}
        </div>
      )}
    </div>
  )
}

function CommitList({
  commits,
  currentSha,
  upstreamBaseSha,
  onSelectCommit,
}: {
  commits: CommitInfo[]
  currentSha: string | null
  upstreamBaseSha: string | null
  onSelectCommit: (sha: string) => void
}) {
  const { t, i18n } = useTranslation()
  if (commits.length === 0) {
    return (
      <p className='py-8 text-center text-xs text-muted-foreground'>
        {t('versionHistory.emptyCommits')}
      </p>
    )
  }
  return (
    <ol className='space-y-1.5'>
      {commits.map((commit, index) => {
        const isCurrent = Boolean(currentSha && commit.sha === currentSha)
        const isBase = Boolean(upstreamBaseSha && commit.sha === upstreamBaseSha)
        return (
          <li
            key={commit.sha}
            className='flex items-start gap-2.5 rounded-lg border border-border/70 bg-muted/25 px-3 py-2 text-xs transition-colors hover:border-border hover:bg-muted/45'
          >
            <button
              type='button'
              className='mt-0.5 inline-flex shrink-0 items-center gap-1 rounded bg-background px-1.5 py-0.5 font-mono text-[10px] ring-1 ring-border/70 hover:bg-accent'
              onClick={() => onSelectCommit(commit.sha)}
            >
              {commit.shortSha}
            </button>
            <button
              type='button'
              onClick={() => onSelectCommit(commit.sha)}
              className='min-w-0 flex-1 space-y-0.5 text-left'
            >
              <div className='flex flex-wrap items-center gap-1.5'>
                <span className='font-medium text-foreground'>{commit.message}</span>
                {index === 0 && <Badge variant='outline'>{t('versionHistory.latest')}</Badge>}
                {isCurrent && <Badge variant='secondary'>{t('versionHistory.current')}</Badge>}
                {isBase && <Badge variant='secondary'>{t('versionHistory.installedBase')}</Badge>}
              </div>
              <p className='text-[10px] text-muted-foreground'>
                {[commit.author, formatDate(commit.date, i18n.language)]
                  .filter(Boolean)
                  .join(' · ')}
              </p>
              {commit.body && (
                <p className='pt-1 text-[11px] whitespace-pre-wrap text-muted-foreground'>
                  {commit.body}
                </p>
              )}
            </button>
            <Button
              type='button'
              size='xs'
              variant='ghost'
              className='shrink-0 text-[10px]'
              onClick={() => onSelectCommit(commit.sha)}
            >
              <FileDiff className='size-3' />
              {t('versionHistory.viewDiff')}
            </Button>
          </li>
        )
      })}
    </ol>
  )
}

function mergeUniqueBy<T>(items: T[], key: (item: T) => string): T[] {
  const seen = new Set<string>()
  const out: T[] = []
  for (const item of items) {
    const k = key(item)
    if (seen.has(k)) continue
    seen.add(k)
    out.push(item)
  }
  return out
}
