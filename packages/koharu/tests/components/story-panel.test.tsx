import { QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { StoryPanel } from '@/components/editor/StoryPanel'
import { pagesKey, projectKey, queryClient, type ProjectView } from '@/lib/queries'
import { commands, type PageSummary } from '@koharu/ipc/protocol'

function summary(id: string): PageSummary {
  return { id, size: { width: 100, height: 100 }, background: null, texts: 0, translated: 0 }
}

function project(ids: string[]): ProjectView {
  return {
    name: 'Book',
    page: ids[0] ?? null,
    pages: ids.map(summary),
    history: { steps: [], current: 0 },
    meta: {},
    revisions: {},
  }
}

function show(ids: string[]) {
  queryClient.setQueryData(projectKey, project(ids))
  for (const id of ids) {
    queryClient.setQueryData([...pagesKey, id], {
      page: { id, size: { width: 100, height: 100 }, background: null, layers: [] },
      story: [],
    })
  }
}

function Panel({ ids }: { ids: string[] }) {
  show(ids)
  return <StoryPanel />
}

describe('StoryPanel', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('stays up when a focused page is removed', () => {
    const view = render(
      <QueryClientProvider client={queryClient}>
        <Panel ids={['p1', 'p2', 'p3']} />
      </QueryClientProvider>,
    )

    fireEvent.focus(screen.getByRole('button', { name: 'Page 3' }))
    view.rerender(
      <QueryClientProvider client={queryClient}>
        <Panel ids={['p1', 'p2']} />
      </QueryClientProvider>,
    )

    expect(screen.getByRole('button', { name: 'Page 1' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Page 2' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Page 3' })).not.toBeInTheDocument()
  })

  it('replaces matches across pages as one undoable edit', async () => {
    const edit = vi.spyOn(commands, 'edit').mockResolvedValue({
      revision: 'r2',
      created: [],
      pages: { added: [], changed: ['p1', 'p2'], removed: [], reordered: false },
      layers: [],
      history: { steps: [], current: 1 },
    })
    const makeBlock = (id: string, source: string, translation: string) => ({
      id,
      name: null,
      visible: true,
      opacity: 1,
      locked: false,
      attributes: {},
      kind: 'block',
      role: 'dialogue',
      source: { content: [{ insert: source, attributes: {} }], language: 'ja' },
      translation: { content: [{ insert: translation, attributes: {} }], language: 'en' },
    })
    queryClient.setQueryData(projectKey, {
      name: 'Book',
      page: 'p1',
      pages: [
        { ...summary('p1'), texts: 1, translated: 1 },
        { ...summary('p2'), texts: 1, translated: 1 },
      ],
      history: { steps: [], current: 0 },
      meta: {},
      revisions: {},
    })
    queryClient.setQueryData([...pagesKey, 'p1'], {
      page: {
        id: 'p1',
        size: { width: 100, height: 100 },
        background: null,
        layers: [makeBlock('b1', 'シャーレ', 'Welcome to Tray')],
      },
      story: ['b1'],
    })
    queryClient.setQueryData([...pagesKey, 'p2'], {
      page: {
        id: 'p2',
        size: { width: 100, height: 100 },
        background: null,
        layers: [makeBlock('b2', 'シャーレへ', 'Back at tray again')],
      },
      story: ['b2'],
    })

    render(
      <QueryClientProvider client={queryClient}>
        <StoryPanel />
      </QueryClientProvider>,
    )

    fireEvent.change(screen.getByLabelText('Find in story…'), { target: { value: 'tray' } })
    expect(screen.getByText('1 / 2')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Find and replace' }))
    fireEvent.change(screen.getByLabelText('Replace with…'), { target: { value: 'Schale' } })
    fireEvent.click(screen.getByRole('button', { name: 'Replace all' }))

    await waitFor(() =>
      expect(edit).toHaveBeenCalledWith({
        label: 'set_text',
        ops: [
          { op: 'set_text', layer: 'b1', text: 'Welcome to Schale' },
          { op: 'set_text', layer: 'b2', text: 'Back at Schale again' },
        ],
      }),
    )
  })
})
