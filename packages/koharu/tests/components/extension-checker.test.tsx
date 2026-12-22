import { QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ExtensionChecker, useExtensionChecker } from '@/components/start/ExtensionChecker'
import { queryClient } from '@/lib/queries'
import { commands, type ExtensionCheckerState } from '@koharu/ipc/protocol'
import { TooltipProvider } from '@koharu/ui/components/tooltip'

function makeState(): ExtensionCheckerState {
  return {
    report: {
      checkedAt: '2026-12-20T04:50:00Z',
      anymexDetected: true,
      anymexExtensionsDir: '/Users/me/Documents/AnymeX/Extensions/Aniyomi',
      sourceErrors: [],
      totalCuratedSites: 2,
      totalMirrors: 2,
      installedCuratedCount: 1,
      missingExtensionCount: 1,
      newSinceLastSnapshotCount: 1,
      curatedResults: [
        {
          entry: {
            id: 'everythingmoe_manhwa_raws:nicelink22',
            sourceId: 'everythingMoeManhwaRaws',
            slug: 'nicelink22',
            name: 'nicelink (wolftoon)',
            primaryUrl: 'https://a15c.com/',
            iconUrl: null,
            rank: 33,
            isNew: false,
            isStarred: false,
            note: 'Provides raw Manhwa',
            positives: ['Large library'],
            negatives: [],
            mirrors: [
              {
                label: '999',
                url: 'https://wfwf999.com',
                retired: false,
                isCommunity: false,
              },
            ],
          },
          matches: [
            {
              stableKey: 'pkg:eu.kanade.tachiyomi.extension.ko.wolfdotcom',
              pkgName: 'eu.kanade.tachiyomi.extension.ko.wolfdotcom',
              sourceId: 'eu.kanade.tachiyomi.extension.ko.wolfdotcom',
              name: 'Wolf.com',
              lang: 'ko',
              baseUrl: 'https://wfwf541.com',
              iconUrl: null,
              repoUrl: 'https://raw.githubusercontent.com/keiyoushi/extensions/repo/index.pb',
              installedVersion: '1.6.1',
              latestVersion: '1.6.2',
              isInstalled: true,
              hasUpdate: true,
              isRemovedFromRepo: false,
              isBuiltinKoharu: false,
              matchedVia: 'mirror:999',
              matchedUrl: 'https://wfwf999.com',
              domainDrifted: true,
              curatedSiteName: 'nicelink (wolftoon)',
              curatedSourceId: 'everythingMoeManhwaRaws',
            },
          ],
          isNewlyAddedToList: false,
          addedMirrors: [],
          removedMirrors: [],
          primaryUrlChangedFrom: null,
          supportedByKoharuGallery: false,
        },
        {
          entry: {
            id: 'fmhy_manga_stars:comix',
            sourceId: 'fmhyMangaStars',
            slug: 'comix',
            name: 'Comix',
            primaryUrl: 'https://comix.li/',
            iconUrl: null,
            rank: 1,
            isNew: false,
            isStarred: true,
            note: null,
            positives: [],
            negatives: [],
            mirrors: [
              {
                label: '2',
                url: 'https://comix.st/',
                retired: false,
                isCommunity: false,
              },
            ],
          },
          matches: [
            {
              stableKey: 'pkg:eu.kanade.tachiyomi.extension.en.comix',
              pkgName: 'eu.kanade.tachiyomi.extension.en.comix',
              sourceId: 'eu.kanade.tachiyomi.extension.en.comix',
              name: 'Comix',
              lang: 'en',
              baseUrl: 'https://comix.ws',
              iconUrl: null,
              repoUrl: 'https://raw.githubusercontent.com/keiyoushi/extensions/repo/index.pb',
              installedVersion: null,
              latestVersion: '1.6.9',
              isInstalled: false,
              hasUpdate: false,
              isRemovedFromRepo: false,
              isBuiltinKoharu: false,
              matchedVia: 'primary',
              matchedUrl: 'https://comix.li/',
              domainDrifted: false,
              curatedSiteName: 'Comix',
              curatedSourceId: 'fmhyMangaStars',
            },
          ],
          isNewlyAddedToList: true,
          addedMirrors: ['https://comix.st/'],
          removedMirrors: [],
          primaryUrlChangedFrom: null,
          supportedByKoharuGallery: false,
        },
      ],
      updates: [
        {
          stableKey: 'pkg:eu.kanade.tachiyomi.extension.ko.wolfdotcom',
          pkgName: 'eu.kanade.tachiyomi.extension.ko.wolfdotcom',
          sourceId: 'eu.kanade.tachiyomi.extension.ko.wolfdotcom',
          name: 'Wolf.com',
          lang: 'ko',
          baseUrl: 'https://wfwf541.com',
          iconUrl: null,
          repoUrl: 'https://raw.githubusercontent.com/keiyoushi/extensions/repo/index.pb',
          installedVersion: '1.6.1',
          latestVersion: '1.6.2',
          isInstalled: true,
          hasUpdate: true,
          isRemovedFromRepo: false,
          isBuiltinKoharu: false,
          matchedVia: 'mirror:999',
          matchedUrl: 'https://wfwf999.com',
          domainDrifted: true,
          curatedSiteName: 'nicelink (wolftoon)',
          curatedSourceId: 'everythingMoeManhwaRaws',
        },
      ],
      missingInstallable: [],
      removed: [],
      mirrorResults: [],
      unlisted: [],
      builtinStatus: {
        pinnedRev: 'ca44f2426171b1d31e7e0f7b1106496bfa6171eb',
        latestRev: 'ca44f2426171b1d31e7e0f7b1106496bfa6171eb',
        latestDate: '2026-12-14T06:53:17Z',
        latestMessage: 'perf: defer page discovery',
        behindCount: 0,
        canUpdateLocalWorkspace: true,
        builtinSites: [
          { id: 'pixiv_comic', name: 'pixivコミック', matchedCuratedNames: ['Pixiv Comics'] },
        ],
        recentCommits: [],
      },
    },
    history: [
      {
        id: '1',
        timestamp: '2026-12-20T04:50:00Z',
        trigger: 'baseline',
        summary: 'Initial baseline captured',
        changes: [
          {
            kind: 'baseline',
            title: 'Initial baseline captured',
            detail: '2 curated sites tracked',
            url: null,
            sourceId: null,
          },
        ],
        sites: [],
        extensions: [],
      },
    ],
  }
}

describe('ExtensionChecker', () => {
  afterEach(() => {
    vi.restoreAllMocks()
    useExtensionChecker.setState({
      dialogOpen: false,
      report: null,
      history: [],
      checking: false,
      error: null,
      actionBanner: null,
      upstreamCommits: [],
      loadingUpstream: false,
      fmhyDiffs: {},
      loadingDiffs: {},
    })
  })

  it('loads curated report, shows updates, mirrors, and snapshot history', async () => {
    vi.spyOn(commands, 'getExtensionCheckerHistory').mockResolvedValue([])
    vi.spyOn(commands, 'checkExtensions').mockResolvedValue(makeState())
    vi.spyOn(commands, 'getExtensionUpstreamCommits').mockResolvedValue([])

    render(
      <QueryClientProvider client={queryClient}>
        <TooltipProvider>
          <ExtensionChecker />
        </TooltipProvider>
      </QueryClientProvider>,
    )

    expect(await screen.findByText('Wolf.com')).toBeInTheDocument()
    expect(screen.getByText('v1.6.1 → v1.6.2')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /Version History/i }))
    await waitFor(() => {
      expect(screen.getAllByText(/Initial baseline captured/i).length).toBeGreaterThan(0)
    })
  })

  it('shows Missing / Latest count matching missingInstallable sites when none are installable', async () => {
    const state = makeState()
    state.report!.updates = []
    state.report!.missingExtensionCount = 0
    state.report!.missingInstallable = [
      {
        entry: {
          id: 'everythingmoe_manga_raws:mangaraw4u',
          sourceId: 'everythingMoeMangaRaws',
          slug: 'mangaraw4u',
          name: 'MangaRaw4u',
          primaryUrl: 'https://mangaraw4u.com/',
          iconUrl: null,
          rank: 64,
          isNew: false,
          isStarred: false,
          note: null,
          positives: [],
          negatives: [],
          mirrors: [],
        },
        matches: [],
        isNewlyAddedToList: false,
        addedMirrors: [],
        removedMirrors: [],
        primaryUrlChangedFrom: null,
        supportedByKoharuGallery: false,
      },
      {
        entry: {
          id: 'fmhy_manga_stars:nyaa',
          sourceId: 'fmhyMangaStars',
          slug: 'nyaa',
          name: 'Nyaa Manga / LNs',
          primaryUrl: 'https://nyaa.si/?f=0&c=3_0&q=',
          iconUrl: null,
          rank: 8,
          isNew: false,
          isStarred: true,
          note: 'Torrents',
          positives: [],
          negatives: [],
          mirrors: [],
        },
        matches: [],
        isNewlyAddedToList: false,
        addedMirrors: [],
        removedMirrors: [],
        primaryUrlChangedFrom: null,
        supportedByKoharuGallery: false,
      },
    ]

    vi.spyOn(commands, 'getExtensionCheckerHistory').mockResolvedValue([])
    vi.spyOn(commands, 'checkExtensions').mockResolvedValue(state)
    vi.spyOn(commands, 'getExtensionUpstreamCommits').mockResolvedValue([])

    render(
      <QueryClientProvider client={queryClient}>
        <TooltipProvider>
          <ExtensionChecker />
        </TooltipProvider>
      </QueryClientProvider>,
    )

    const missingTab = await screen.findByRole('button', { name: /Missing \/ Latest/i })
    expect(missingTab).toHaveTextContent('Missing / Latest2')

    fireEvent.click(missingTab)
    expect(await screen.findByText(/#64 MangaRaw4u/i)).toBeInTheDocument()
    expect(screen.getByText(/#8 Nyaa Manga \/ LNs/i)).toBeInTheDocument()
  })
})
