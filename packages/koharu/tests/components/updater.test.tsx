import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { checkForUpdates, openVersionHistory, Updater, useUpdater } from '@/components/app/Updater'
import { commands, type ReleaseEntry, type UpdateOverview } from '@koharu/ipc/protocol'

const nativeOpenUrl = vi.hoisted(() => vi.fn(async () => undefined))
const nativeRelaunch = vi.hoisted(() => vi.fn(async () => undefined))
const nativeGetVersion = vi.hoisted(() => vi.fn(async () => '0.117.0'))

vi.mock('@tauri-apps/api/app', () => ({ getVersion: nativeGetVersion }))
vi.mock('@tauri-apps/api/core', () => ({
  Channel: class<T> {
    onmessage: ((message: T) => void) | null = null
  },
  invoke: vi.fn(),
}))
vi.mock('@tauri-apps/plugin-opener', () => ({ openUrl: nativeOpenUrl }))
vi.mock('@tauri-apps/plugin-process', () => ({ relaunch: nativeRelaunch }))

function release(overrides: Partial<ReleaseEntry> = {}): ReleaseEntry {
  return {
    repo: 'fork',
    tagName: '0.118.0',
    name: '0.118.0',
    version: '0.118.0',
    targetCommitish: 'abcdef1234567890abcdef1234567890abcdef12',
    body: '# Highlights\n\n- Fixed the canvas\n\n[Full changelog](https://example.com/changelog)',
    prerelease: false,
    publishedAt: '2026-12-08T01:00:00Z',
    htmlUrl: 'https://github.com/LegendZ69/koharu/releases/tag/0.118.0',
    isNewerSemver: true,
    isCurrent: false,
    isUpdateCandidate: true,
    manifestUrl: null,
    asset: {
      name: 'Koharu_0.118.0_aarch64.app.tar.gz',
      downloadUrl: 'https://example.com/Koharu_0.118.0_aarch64.app.tar.gz',
      size: 100_000_000,
      digest: null,
    },
    installMethod: 'directAsset',
    ...overrides,
  }
}

function overview(overrides: Partial<UpdateOverview> = {}): UpdateOverview {
  const forkRelease = release()
  const upstreamRelease = release({
    repo: 'upstream',
    tagName: '0.117.0',
    name: '0.117.0',
    version: '0.117.0',
    body: 'Upstream release notes',
    htmlUrl: 'https://github.com/koharu-rs/koharu/releases/tag/0.117.0',
    isNewerSemver: false,
    isCurrent: true,
    isUpdateCandidate: false,
    installMethod: 'tauriUpdater',
  })

  return {
    build: {
      version: '0.117.0',
      commit: '1111111111111111111111111111111111111111',
      shortCommit: '1111111',
      branch: 'better-koharu',
      commitDate: '2026-12-07T09:12:12+08:00',
      commitMessage: 'feat(ui): add QoL features',
      upstreamBaseCommit: 'd72fc4d71d12d7cb9663a49bbac49522e3942d5a',
      dirty: false,
      target: 'darwin-aarch64-app',
      bundleType: 'app',
      canInstallInApp: true,
      isDev: false,
      workspaceDir: null,
      hasLocalGit: false,
      localCommit: null,
      localShortCommit: null,
      localBranch: null,
      localUpstreamBaseCommit: null,
      localDirty: false,
      localAheadOfBuild: false,
    },
    fork: {
      repo: 'fork',
      slug: 'LegendZ69/koharu',
      branch: 'better-koharu',
      htmlUrl: 'https://github.com/LegendZ69/koharu/tree/better-koharu',
      commitCheck: {
        latest: {
          sha: 'abcdef1234567890abcdef1234567890abcdef12',
          shortSha: 'abcdef1',
          message: 'feat: latest fork commit',
          body: null,
          author: 'LegendZ69',
          date: '2026-12-08T01:00:00Z',
          url: 'https://github.com/LegendZ69/koharu/commit/abcdef1',
        },
        status: 'behind',
        behindBy: 2,
        aheadBy: 0,
        compareUrl: 'https://github.com/LegendZ69/koharu/compare/1111111...better-koharu',
        recentCommits: [
          {
            sha: 'abcdef1234567890abcdef1234567890abcdef12',
            shortSha: 'abcdef1',
            message: 'feat: latest fork commit',
            body: null,
            author: 'LegendZ69',
            date: '2026-12-08T01:00:00Z',
            url: 'https://github.com/LegendZ69/koharu/commit/abcdef1',
          },
          {
            sha: '1111111111111111111111111111111111111111',
            shortSha: '1111111',
            message: 'feat(ui): add QoL features',
            body: null,
            author: 'LegendZ69',
            date: '2026-12-07T09:12:12+08:00',
            url: 'https://github.com/LegendZ69/koharu/commit/1111111',
          },
        ],
      },
      latestRelease: forkRelease,
      releases: [forkRelease],
      error: null,
    },
    upstream: {
      repo: 'upstream',
      slug: 'koharu-rs/koharu',
      branch: 'main',
      htmlUrl: 'https://github.com/koharu-rs/koharu/tree/main',
      commitCheck: {
        latest: {
          sha: 'd72fc4d71d12d7cb9663a49bbac49522e3942d5a',
          shortSha: 'd72fc4d',
          message: 'chore(main): release 0.117.0 (#1921)',
          body: null,
          author: 'github-actions[bot]',
          date: '2026-12-06T07:42:37+09:00',
          url: 'https://github.com/koharu-rs/koharu/commit/d72fc4d',
        },
        status: 'upToDate',
        behindBy: 0,
        aheadBy: 0,
        compareUrl: null,
        recentCommits: [
          {
            sha: 'd72fc4d71d12d7cb9663a49bbac49522e3942d5a',
            shortSha: 'd72fc4d',
            message: 'chore(main): release 0.117.0 (#1921)',
            body: null,
            author: 'github-actions[bot]',
            date: '2026-12-06T07:42:37+09:00',
            url: 'https://github.com/koharu-rs/koharu/commit/d72fc4d',
          },
        ],
      },
      latestRelease: upstreamRelease,
      releases: [upstreamRelease],
      error: null,
    },
    checkedAtMs: 1_700_000_000_000,
    ...overrides,
  }
}

beforeEach(() => {
  nativeOpenUrl.mockClear()
  nativeRelaunch.mockClear()
  useUpdater.setState({
    dialog: null,
    overview: null,
    historyOpen: false,
    historyRepo: 'fork',
    historySection: 'releases',
    historyLoading: false,
    historyError: null,
  })
})

describe('updater', () => {
  it('renders Markdown release notes inside a viewport-bounded scroll area', async () => {
    vi.spyOn(commands, 'checkUpdates').mockResolvedValue(overview())

    render(<Updater />)

    const heading = await screen.findByRole('heading', { level: 1, name: 'Highlights' })
    const title = screen.getByRole('heading', {
      level: 2,
      name: 'Update available',
    })
    const copy = title.parentElement
    const header = copy?.parentElement
    expect(copy).toContainElement(
      header?.querySelector('[data-slot="alert-dialog-description"]') ?? null,
    )
    expect(header).toHaveClass('flex', 'flex-row', 'items-start', 'gap-4', 'text-left')
    expect(header).not.toHaveClass('grid', 'text-center')
    expect(screen.getByRole('listitem')).toHaveTextContent('Fixed the canvas')
    expect(heading.closest('[data-slot="scroll-area"]')).toHaveClass(
      'h-64',
      'max-h-[40dvh]',
      'min-h-0',
    )
    expect(screen.getByRole('alertdialog')).toHaveClass(
      'flex',
      'max-h-[calc(100dvh-2rem)]',
      'flex-col',
      'overflow-hidden',
    )

    fireEvent.click(screen.getByRole('link', { name: 'Full changelog' }))
    expect(nativeOpenUrl).toHaveBeenCalledWith('https://example.com/changelog')
  })

  it('shows commit checks, inline full changelog, and in-app local update when new commits exist', async () => {
    const user = userEvent.setup()
    const base = overview({
      build: {
        ...overview().build,
        workspaceDir: '/tmp/koharu',
        hasLocalGit: true,
      },
    })
    vi.spyOn(commands, 'checkUpdates').mockResolvedValue({
      ...base,
      fork: {
        ...base.fork,
        latestRelease: null,
        releases: [],
      },
    })
    const changelogSpy = vi.spyOn(commands, 'getUpdateChangelog').mockResolvedValue({
      repo: 'fork',
      baseRef: '1111111',
      headRef: 'better-koharu',
      status: 'behind',
      aheadBy: 0,
      behindBy: 2,
      totalCommits: 2,
      commits: base.fork.commitCheck!.recentCommits,
      releases: [],
      files: [
        {
          filename: 'crates/koharu-scene/src/history.rs',
          previousFilename: null,
          status: 'added',
          additions: 120,
          deletions: 0,
          changes: 120,
          patch: '@@ -0,0 +1,2 @@\n+pub struct StepDiff {}\n',
        },
      ],
      truncated: false,
    })
    const rebuildSpy = vi.spyOn(commands, 'rebuildLocalApp').mockImplementation(async (_, ch) => {
      ch.onmessage?.({ event: 'stage', data: { message: 'Building app…' } })
      ch.onmessage?.({ event: 'finished' })
      return true
    })

    render(<Updater />)
    await act(async () => {
      await checkForUpdates(true)
    })

    expect(await screen.findByRole('heading', { name: 'Updates available' })).toBeInTheDocument()
    expect(screen.getByText('2 new commits')).toBeInTheDocument()
    expect(screen.getByText('Up to date')).toBeInTheDocument()

    // Full changelog loads automatically inline inside Check for Updates without leaving the dialog
    await waitFor(() => expect(changelogSpy).toHaveBeenCalledWith('fork', null, null))
    expect(nativeOpenUrl).not.toHaveBeenCalled()
    expect(await screen.findByText(/2 commits/)).toBeInTheDocument()

    // Switch to Files sub-tab and inspect unified diff inline inside Check for Updates
    await user.click(screen.getByRole('button', { name: /Files \(1\)/i }))
    expect(await screen.findByText('crates/koharu-scene/src/history.rs')).toBeInTheDocument()
    expect(screen.getByText('+pub struct StepDiff {}')).toBeInTheDocument()

    // Trigger in-app Sync & Update directly from Check for Updates
    await user.click(screen.getByRole('button', { name: /Sync & Update App/i }))
    await waitFor(() => expect(rebuildSpy).toHaveBeenCalledWith('fork', expect.anything()))
    await waitFor(() => expect(nativeRelaunch).toHaveBeenCalledTimes(1))
  })

  it('displays version history for releases and commits and installs updates in-app', async () => {
    const user = userEvent.setup()
    vi.spyOn(commands, 'checkUpdates').mockResolvedValue(overview())
    const installSpy = vi.spyOn(commands, 'installUpdate').mockImplementation(async (_, __, ch) => {
      ch.onmessage?.({ event: 'started', data: { contentLength: 100 } })
      ch.onmessage?.({ event: 'progress', data: { chunkLength: 100 } })
      ch.onmessage?.({ event: 'installing' })
      ch.onmessage?.({ event: 'finished' })
      return true
    })

    render(<Updater />)
    await screen.findByRole('heading', { name: 'Update available' })
    await user.click(screen.getByRole('button', { name: 'Later' }))

    act(() => {
      openVersionHistory()
    })

    expect(await screen.findByRole('heading', { name: 'Version History' })).toBeInTheDocument()
    expect(screen.getByText('0.118.0')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: /Commits/i }))
    expect(await screen.findByText('feat(ui): add QoL features')).toBeInTheDocument()
    expect(screen.getAllByText('feat: latest fork commit')).toHaveLength(2)

    await user.click(screen.getByRole('tab', { name: /Upstream/i }))
    await user.click(screen.getByRole('button', { name: /Releases/i }))
    expect(await screen.findByText('Upstream release notes')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Reinstall' }))

    await waitFor(() =>
      expect(installSpy).toHaveBeenCalledWith('upstream', '0.117.0', expect.anything()),
    )
    await waitFor(() => expect(nativeRelaunch).toHaveBeenCalledTimes(1))
  })

  it('shows installation errors and retries when asked', async () => {
    const user = userEvent.setup()
    vi.spyOn(commands, 'checkUpdates').mockResolvedValue(overview())
    const installSpy = vi
      .spyOn(commands, 'installUpdate')
      .mockRejectedValueOnce(new Error('Checksum mismatch'))
      .mockResolvedValueOnce(true)

    render(<Updater />)
    await screen.findByRole('heading', { name: 'Update available' })
    await user.click(screen.getByRole('button', { name: 'Update' }))

    expect(await screen.findByRole('heading', { name: 'Update failed' })).toBeInTheDocument()
    expect(screen.getByText('Checksum mismatch')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Retry' }))
    await waitFor(() => expect(installSpy).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(nativeRelaunch).toHaveBeenCalledTimes(1))
  })

  it('reports newer upstream release on manual check instead of claiming current build is latest', async () => {
    const user = userEvent.setup()
    const base = overview()
    const upstreamLatest = release({
      repo: 'upstream',
      tagName: '0.122.1',
      name: '0.122.1',
      version: '0.122.1',
      body: 'Upstream 0.122.1 notes',
      htmlUrl: 'https://github.com/koharu-rs/koharu/releases/tag/0.122.1',
      isNewerSemver: true,
      isCurrent: false,
      isUpdateCandidate: true,
      installMethod: 'tauriUpdater',
    })
    vi.spyOn(commands, 'checkUpdates').mockResolvedValue({
      ...base,
      fork: {
        ...base.fork,
        latestRelease: null,
        releases: [],
      },
      upstream: {
        ...base.upstream,
        latestRelease: upstreamLatest,
        releases: [upstreamLatest],
      },
    })

    render(<Updater />)
    // Startup check stays quiet for upstream-only updates.
    await waitFor(() => expect(commands.checkUpdates).toHaveBeenCalledWith(false))
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()

    // Manual check surfaces 0.122.1 rather than falsely claiming 0.117.0 is latest.
    await act(async () => {
      await checkForUpdates(true)
    })

    expect(await screen.findByRole('heading', { name: 'Update available' })).toBeInTheDocument()
    expect(screen.getByText('0.122.1')).toBeInTheDocument()
    expect(screen.getByText('Upstream 0.122.1 notes')).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'You’re up to date' })).not.toBeInTheDocument()

    // Clicking Update on an upstream release installs immediately without confirmation.
    const install = vi
      .spyOn(commands, 'installUpdate')
      .mockImplementation(() => new Promise(() => undefined))
    await user.click(screen.getByRole('button', { name: 'Update' }))
    await waitFor(() =>
      expect(install).toHaveBeenCalledWith('upstream', '0.122.1', expect.anything()),
    )
  })

  it('opens commit diffs in-app and supports in-app download and local git sync for unpackaged builds', async () => {
    const user = userEvent.setup()
    const base = overview({
      build: {
        ...overview().build,
        canInstallInApp: false,
        workspaceDir: '/tmp/koharu',
        hasLocalGit: true,
      },
    })
    vi.spyOn(commands, 'checkUpdates').mockResolvedValue(base)
    const detailSpy = vi.spyOn(commands, 'getCommitDetail').mockResolvedValue({
      commit: base.fork.commitCheck!.latest,
      additions: 4,
      deletions: 1,
      totalChanges: 5,
      files: [
        {
          filename: 'packages/koharu/components/app/Updater.tsx',
          previousFilename: null,
          status: 'modified',
          additions: 4,
          deletions: 1,
          changes: 5,
          patch: '@@ -1,2 +1,5 @@\n-old line\n+new line\n',
        },
      ],
      truncated: false,
    })
    const downloadSpy = vi
      .spyOn(commands, 'downloadReleaseAsset')
      .mockImplementation(async (_, __, ch) => {
        ch.onmessage?.({ event: 'started', data: { contentLength: 100 } })
        ch.onmessage?.({ event: 'progress', data: { chunkLength: 100 } })
        ch.onmessage?.({ event: 'finished' })
        return '/tmp/Downloads/Koharu_0.118.0_aarch64.app.tar.gz'
      })
    const syncSpy = vi.spyOn(commands, 'syncLocalRepo').mockResolvedValue({
      status: 'updated',
      updated: true,
      summary: 'Fast-forwarded better-koharu by 2 commits.',
      previousCommit: '1111111111111111111111111111111111111111',
      newCommit: 'abcdef1234567890abcdef1234567890abcdef12',
      remoteCommit: 'abcdef1234567890abcdef1234567890abcdef12',
      needsRebuild: true,
    })

    render(<Updater />)
    await screen.findByRole('heading', { name: 'Update available' })

    // Unpackaged build downloads installer in-app instead of opening browser
    await user.click(screen.getByRole('button', { name: 'Download in app' }))
    await waitFor(() =>
      expect(downloadSpy).toHaveBeenCalledWith('fork', '0.118.0', expect.anything()),
    )
    expect(await screen.findByRole('heading', { name: 'Installer downloaded' })).toBeInTheDocument()
    expect(screen.getByText('/tmp/Downloads/Koharu_0.118.0_aarch64.app.tar.gz')).toBeInTheDocument()
    expect(nativeOpenUrl).not.toHaveBeenCalled()

    // Open Version History, inspect commit detail in-app, and trigger local git sync
    await user.click(screen.getByRole('button', { name: 'Version History' }))
    expect(await screen.findByRole('heading', { name: 'Version History' })).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: /abcdef1/i }))
    await waitFor(() =>
      expect(detailSpy).toHaveBeenCalledWith('fork', 'abcdef1234567890abcdef1234567890abcdef12'),
    )
    expect(
      await screen.findByText('packages/koharu/components/app/Updater.tsx'),
    ).toBeInTheDocument()
    expect(screen.getByText('+new line')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Back' }))
    await user.click(screen.getAllByRole('button', { name: 'Sync local repo' })[0])
    await waitFor(() => expect(syncSpy).toHaveBeenCalledWith('fork'))
    expect(
      await screen.findByRole('heading', { name: 'Local repository synced' }),
    ).toBeInTheDocument()
    expect(screen.getByText('Fast-forwarded better-koharu by 2 commits.')).toBeInTheDocument()
  })
})
