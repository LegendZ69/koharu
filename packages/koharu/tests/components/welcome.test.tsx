import { QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { TitleBar } from '@/components/app/TitleBar'
import { StartView } from '@/components/start/StartView'
import { projectKey, projectsKey, queryClient, refresh, useProject } from '@/lib/queries'
import { commands, type DeletedProject, type ProjectSummary } from '@koharu/ipc/protocol'
import { Toaster, toast } from '@koharu/ui/components/toast'
import { TooltipProvider } from '@koharu/ui/components/tooltip'

function makeSummary(overrides: Partial<ProjectSummary> & { name: string }): ProjectSummary {
  return {
    modifiedMs: Date.now() - 3 * 3600 * 1000,
    pages: 0,
    processedPages: 0,
    completedPages: 0,
    totalTexts: 0,
    translatedTexts: 0,
    exported: false,
    exportedAtMs: null,
    ...overrides,
  }
}

function makeDeleted(
  overrides: Partial<DeletedProject> & { id: string; name: string },
): DeletedProject {
  return {
    deletedAtMs: Date.now(),
    pages: 0,
    completedPages: 0,
    sizeBytes: 0,
    ...overrides,
  }
}

function ProjectFlow() {
  const project = useProject().data
  return project ? <p>Opened {project.name}</p> : <StartView />
}

/** The desktop with `open` as its open project, empty. */
function desktop(open: () => string | null) {
  vi.spyOn(commands, 'getOpenProject').mockImplementation(async () => open())
  vi.spyOn(commands, 'getShownPage').mockResolvedValue(null)
  vi.spyOn(commands, 'query').mockImplementation(async (query) =>
    query.query === 'get_project'
      ? { id: 'project', version: '1', pages: [], meta: {} }
      : { steps: [], current: 0 },
  )
}

function renderProjectFlow() {
  return render(
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        <ProjectFlow />
      </TooltipProvider>
    </QueryClientProvider>,
  )
}

function renderStartView() {
  return render(
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        <StartView />
        <Toaster />
      </TooltipProvider>
    </QueryClientProvider>,
  )
}

describe('StartView', () => {
  // jsdom lays nothing out, so the project list, which shows only the rows its height holds,
  // would show none.
  beforeEach(() => {
    vi.spyOn(Element.prototype, 'clientHeight', 'get').mockReturnValue(400)
    vi.spyOn(commands, 'listDeletedProjects').mockResolvedValue([])
    vi.spyOn(commands, 'getKeyboard').mockResolvedValue({})
  })
  afterEach(() => {
    act(() => {
      toast.close()
    })
    vi.restoreAllMocks()
  })

  it('creates a managed project by name', async () => {
    let opened = false
    desktop(() => (opened ? 'Volume 1' : null))
    vi.spyOn(commands, 'listProjects').mockResolvedValue([])
    const create = vi.spyOn(commands, 'create').mockImplementation(async () => {
      opened = true
      return null
    })
    renderProjectFlow()
    expect(await screen.findByRole('heading', { name: 'Projects' })).toBeInTheDocument()
    fireEvent.change(screen.getByRole('textbox', { name: 'Project name' }), {
      target: { value: 'Volume 1' },
    })
    const createButton = screen.getByRole('button', { name: 'Create' })
    await waitFor(() => expect(createButton).toBeEnabled())
    fireEvent.click(createButton)
    await waitFor(() => expect(create).toHaveBeenCalledWith('Volume 1'))
    expect(await screen.findByText('Opened Volume 1')).toBeInTheDocument()
  })

  it('opens a managed project without reloading the application', async () => {
    let opened = false
    desktop(() => (opened ? 'Blue Archive' : null))
    vi.spyOn(commands, 'listProjects').mockResolvedValue([makeSummary({ name: 'Blue Archive' })])
    const open = vi.spyOn(commands, 'open').mockImplementation(async () => {
      opened = true
      return null
    })
    renderProjectFlow()

    const project = (await screen.findByText('Blue Archive')).closest('button')
    if (!project) throw new Error('project row is not interactive')
    await waitFor(() => expect(project).toBeEnabled())
    fireEvent.click(project)

    await waitFor(() => expect(open).toHaveBeenCalledWith('Blue Archive'))
    expect(await screen.findByText('Opened Blue Archive')).toBeInTheDocument()
  })

  it('deletes a managed project immediately without confirmation and restores it from the Undo toast', async () => {
    let projects: ProjectSummary[] = [makeSummary({ name: 'Blue Archive' })]
    let trashed: DeletedProject[] = []
    vi.spyOn(commands, 'listProjects').mockImplementation(async () => [...projects])
    vi.spyOn(commands, 'listDeletedProjects').mockImplementation(async () => [...trashed])
    const remove = vi.spyOn(commands, 'deleteProject').mockImplementation(async (name) => {
      projects = projects.filter((project) => project.name !== name)
      const entry = makeDeleted({ id: 'trash-1', name, pages: 12, sizeBytes: 4 * 1024 * 1024 })
      trashed = [entry, ...trashed]
      return entry
    })
    const undo = vi.spyOn(commands, 'undoDeleteProject').mockImplementation(async (id) => {
      const entry = id ? trashed.find((item) => item.id === id) : trashed[0]
      if (!entry) return null
      trashed = trashed.filter((item) => item.id !== entry.id)
      projects = [makeSummary({ name: entry.name }), ...projects]
      return { id: entry.id, originalName: entry.name, name: entry.name }
    })
    renderStartView()

    const deleteButton = await screen.findByRole('button', { name: 'Delete Blue Archive' })
    await waitFor(() => expect(deleteButton).toBeEnabled())
    fireEvent.click(deleteButton)

    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
    await waitFor(() => expect(remove).toHaveBeenCalledWith('Blue Archive'))
    expect(await screen.findByText('Project deleted')).toBeInTheDocument()
    expect(await screen.findByRole('button', { name: 'Delete history (1)' })).toBeInTheDocument()

    fireEvent.click(await screen.findByRole('button', { name: 'Undo' }))
    await waitFor(() => expect(undo).toHaveBeenCalledWith('trash-1'))
    expect(await screen.findByText('Blue Archive')).toBeInTheDocument()
    await waitFor(() =>
      expect(screen.queryByRole('button', { name: 'Delete history (1)' })).not.toBeInTheDocument(),
    )
  })

  it('shows delete history so the user can choose which deleted project(s) to restore or permanently remove', async () => {
    const user = userEvent.setup()
    let projects: ProjectSummary[] = [
      makeSummary({ name: 'First Manga', pages: 48, completedPages: 12 }),
      makeSummary({ name: 'Second Manga', pages: 24, completedPages: 24 }),
      makeSummary({ name: 'Third Manga', pages: 10, completedPages: 0 }),
    ]
    let trashed: DeletedProject[] = []
    let seq = 0
    vi.spyOn(commands, 'listProjects').mockImplementation(async () => [...projects])
    vi.spyOn(commands, 'listDeletedProjects').mockImplementation(async () => [...trashed])
    vi.spyOn(commands, 'deleteProject').mockImplementation(async (name) => {
      const summary = projects.find((project) => project.name === name)
      projects = projects.filter((project) => project.name !== name)
      const entry = makeDeleted({
        id: `trash-${++seq}`,
        name,
        pages: summary?.pages ?? 0,
        completedPages: summary?.completedPages ?? 0,
        sizeBytes: seq * 2 * 1024 * 1024,
      })
      trashed = [entry, ...trashed]
      return entry
    })
    const undo = vi.spyOn(commands, 'undoDeleteProject').mockImplementation(async (id) => {
      const entry = id ? trashed.find((item) => item.id === id) : trashed[0]
      if (!entry) return null
      trashed = trashed.filter((item) => item.id !== entry.id)
      projects = [makeSummary({ name: entry.name }), ...projects]
      return { id: entry.id, originalName: entry.name, name: entry.name }
    })
    const purge = vi.spyOn(commands, 'purgeDeletedProjects').mockImplementation(async (id) => {
      if (id === null) {
        const count = trashed.length
        trashed = []
        return count
      }
      const before = trashed.length
      trashed = trashed.filter((item) => item.id !== id)
      return before - trashed.length
    })
    renderStartView()

    fireEvent.click(await screen.findByRole('button', { name: 'Delete First Manga' }))
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Delete history (1)' })).toBeInTheDocument(),
    )
    fireEvent.click(await screen.findByRole('button', { name: 'Delete Second Manga' }))
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Delete history (2)' })).toBeInTheDocument(),
    )
    fireEvent.click(await screen.findByRole('button', { name: 'Delete Third Manga' }))
    const historyTrigger = await screen.findByRole('button', { name: 'Delete history (3)' })
    expect(historyTrigger).toHaveTextContent('3')

    // Ctrl/Cmd+Z while a text input is focused must not restore deleted projects.
    const nameInput = screen.getByRole('textbox', { name: 'Project name' })
    await user.click(nameInput)
    fireEvent.keyDown(nameInput, { key: 'z', code: 'KeyZ', ctrlKey: true })
    expect(undo).not.toHaveBeenCalled()

    // Open Delete history and restore the oldest entry (First Manga), leaving Third & Second in history.
    await user.click(historyTrigger)
    expect(await screen.findByRole('button', { name: 'Restore First Manga' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Restore Second Manga' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Restore Third Manga' })).toBeInTheDocument()

    // Ctrl+Z while the Delete history popover is open must not blindly restore LIFO.
    fireEvent.keyDown(document.body, { key: 'z', code: 'KeyZ', ctrlKey: true })
    expect(undo).not.toHaveBeenCalled()

    await user.click(screen.getByRole('button', { name: 'Restore First Manga' }))
    await waitFor(() => expect(undo).toHaveBeenCalledWith('trash-1'))
    expect(await screen.findByText('First Manga')).toBeInTheDocument()
    await waitFor(() =>
      expect(screen.queryByRole('button', { name: 'Restore First Manga' })).not.toBeInTheDocument(),
    )

    // Permanently remove Second Manga from delete history without restoring it.
    await user.click(screen.getByRole('button', { name: 'Delete Second Manga permanently' }))
    await waitFor(() => expect(purge).toHaveBeenCalledWith('trash-2'))
    await waitFor(() =>
      expect(
        screen.queryByRole('button', { name: 'Restore Second Manga' }),
      ).not.toBeInTheDocument(),
    )
    await waitFor(() => expect(screen.queryByText('Second Manga')).not.toBeInTheDocument())

    // Close popover and press Ctrl+Z to restore the remaining entry (Third Manga).
    await user.keyboard('{Escape}')
    fireEvent.keyDown(document.body, { key: 'z', code: 'KeyZ', ctrlKey: true })
    await waitFor(() => expect(undo).toHaveBeenCalledWith(null))
    expect(await screen.findByText('Third Manga')).toBeInTheDocument()
  })

  it('supports multi-selecting items to restore and clearing delete history with confirmation', async () => {
    const user = userEvent.setup()
    let projects: ProjectSummary[] = []
    let trashed: DeletedProject[] = [
      makeDeleted({ id: 't-3', name: 'Newest', pages: 12, sizeBytes: 5 * 1024 * 1024 }),
      makeDeleted({ id: 't-2', name: 'Middle', pages: 20, sizeBytes: 10 * 1024 * 1024 }),
      makeDeleted({ id: 't-1', name: 'Oldest', pages: 8, sizeBytes: 3 * 1024 * 1024 }),
    ]
    vi.spyOn(commands, 'listProjects').mockImplementation(async () => [...projects])
    vi.spyOn(commands, 'listDeletedProjects').mockImplementation(async () => [...trashed])
    const undo = vi.spyOn(commands, 'undoDeleteProject').mockImplementation(async (id) => {
      const entry = trashed.find((item) => item.id === id)
      if (!entry) return null
      trashed = trashed.filter((item) => item.id !== entry.id)
      projects = [makeSummary({ name: entry.name }), ...projects]
      return { id: entry.id, originalName: entry.name, name: entry.name }
    })
    const purge = vi.spyOn(commands, 'purgeDeletedProjects').mockImplementation(async (id) => {
      if (id === null) {
        const count = trashed.length
        trashed = []
        return count
      }
      trashed = trashed.filter((item) => item.id !== id)
      return 1
    })

    renderStartView()

    await user.click(await screen.findByRole('button', { name: 'Delete history (3)' }))
    await user.click(await screen.findByRole('checkbox', { name: 'Select Oldest' }))
    await user.click(screen.getByRole('checkbox', { name: 'Select Newest' }))

    await user.click(screen.getByRole('button', { name: 'Restore (2)' }))
    await waitFor(() => expect(undo).toHaveBeenCalledTimes(2))
    expect(undo).toHaveBeenCalledWith('t-1')
    expect(undo).toHaveBeenCalledWith('t-3')
    expect(await screen.findByText('Oldest')).toBeInTheDocument()
    expect(screen.getByText('Newest')).toBeInTheDocument()

    // Clear the remaining item with confirmation.
    await user.click(screen.getByRole('button', { name: 'Clear' }))
    expect(screen.getByText('Permanently delete 1 item?')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Delete all' }))
    await waitFor(() => expect(purge).toHaveBeenCalledWith(null))
    expect(await screen.findByText('No deleted projects')).toBeInTheDocument()
  })

  it('enables Edit -> Undo delete in TitleBar on the start screen when deleted projects exist', async () => {
    const user = userEvent.setup()
    queryClient.setQueryData(projectKey, null)
    vi.spyOn(commands, 'getOpenProject').mockResolvedValue(null)
    vi.spyOn(commands, 'listDeletedProjects').mockResolvedValue([
      makeDeleted({ id: 'trash-9', name: 'Mashiro-kun' }),
    ])
    const undo = vi.spyOn(commands, 'undoDeleteProject').mockResolvedValue({
      id: 'trash-9',
      originalName: 'Mashiro-kun',
      name: 'Mashiro-kun',
    })

    render(
      <QueryClientProvider client={queryClient}>
        <TooltipProvider>
          <TitleBar />
        </TooltipProvider>
      </QueryClientProvider>,
    )

    await user.click(screen.getByRole('menuitem', { name: 'Edit' }))
    const undoItem = await screen.findByRole('menuitem', { name: /Undo delete/i })
    expect(undoItem).not.toHaveAttribute('aria-disabled', 'true')
    fireEvent.click(undoItem)
    await waitFor(() => expect(undo).toHaveBeenCalledWith(null))
  })

  it('shows direct project row actions without a dropdown menu', async () => {
    const user = userEvent.setup()
    vi.spyOn(commands, 'listProjects').mockResolvedValue([
      makeSummary({ name: 'Uramichi Fudousan', pages: 12, processedPages: 4, completedPages: 2 }),
    ])
    const newWindow = vi.spyOn(commands, 'newWindow').mockResolvedValue(null)
    const rename = vi.spyOn(commands, 'renameProject').mockResolvedValue(null)
    const duplicate = vi
      .spyOn(commands, 'duplicateProject')
      .mockResolvedValue('Uramichi Fudousan 2')
    const reveal = vi.spyOn(commands, 'revealProject').mockResolvedValue(null)
    const openInMangayomi = vi.spyOn(commands, 'openInMangayomi').mockResolvedValue(null)
    renderStartView()

    expect(await screen.findByText('Uramichi Fudousan')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Open in New Window' }))
    await waitFor(() => expect(newWindow).toHaveBeenCalledWith('Uramichi Fudousan'))

    await user.click(screen.getByRole('button', { name: 'Read in Mangayomi' }))
    await waitFor(() =>
      expect(openInMangayomi).toHaveBeenCalledWith('Uramichi Fudousan', 'read', null),
    )

    await user.click(screen.getByRole('button', { name: 'Locate in Mangayomi' }))
    await waitFor(() =>
      expect(openInMangayomi).toHaveBeenCalledWith('Uramichi Fudousan', 'locate', null),
    )

    await user.click(screen.getByRole('button', { name: 'Show in Local Source' }))
    await waitFor(() =>
      expect(openInMangayomi).toHaveBeenCalledWith('Uramichi Fudousan', 'local_source', null),
    )

    await user.click(screen.getByRole('button', { name: 'Duplicate' }))
    await waitFor(() => expect(duplicate).toHaveBeenCalledWith('Uramichi Fudousan', null))

    await user.click(screen.getByRole('button', { name: 'Reveal in file manager' }))
    await waitFor(() => expect(reveal).toHaveBeenCalledWith('Uramichi Fudousan'))

    await user.click(screen.getByRole('button', { name: 'Rename' }))
    const renameInputs = screen.getAllByRole('textbox', { name: 'Project name' })
    const dialogInput = renameInputs[renameInputs.length - 1]
    await user.clear(dialogInput)
    await user.type(dialogInput, 'Uramichi Vol 2')
    await user.click(screen.getAllByRole('button', { name: 'Rename' }).at(-1)!)
    await waitFor(() => expect(rename).toHaveBeenCalledWith('Uramichi Fudousan', 'Uramichi Vol 2'))
  })

  it('displays project statuses, filters by status/export, sorts, and imports from start screen', async () => {
    const user = userEvent.setup()
    const now = Date.now()
    vi.spyOn(commands, 'listProjects').mockResolvedValue([
      makeSummary({
        name: 'Chapter 1',
        modifiedMs: now - 4 * 3600 * 1000,
        pages: 20,
        processedPages: 10,
        completedPages: 5,
        totalTexts: 100,
        translatedTexts: 40,
        exported: false,
      }),
      makeSummary({
        name: 'Chapter 2',
        modifiedMs: now - 2 * 86400 * 1000,
        pages: 15,
        processedPages: 15,
        completedPages: 15,
        totalTexts: 60,
        translatedTexts: 60,
        exported: true,
        exportedAtMs: now - 86400 * 1000,
      }),
      makeSummary({
        name: 'Alpha Raw',
        modifiedMs: now - 5 * 86400 * 1000,
        pages: 8,
        processedPages: 0,
        completedPages: 0,
        totalTexts: 0,
        translatedTexts: 0,
        exported: false,
      }),
    ])
    const createFromImport = vi.spyOn(commands, 'createFromImport').mockResolvedValue(true)

    renderStartView()

    expect(await screen.findByText(/Translation 5 \/ 20/)).toBeInTheDocument()
    expect(screen.getByText(/All 15 pages done/)).toBeInTheDocument()
    expect(screen.getByText(/Not processed/)).toBeInTheDocument()
    expect(screen.getByLabelText('In progress')).toBeInTheDocument()
    expect(screen.getByLabelText('Completed')).toBeInTheDocument()

    // Filter to Completed
    await user.click(screen.getByRole('combobox', { name: 'Filter projects' }))
    await user.click(await screen.findByRole('option', { name: 'Completed' }))
    expect(screen.getByText('Chapter 2')).toBeInTheDocument()
    expect(screen.queryByText('Chapter 1')).not.toBeInTheDocument()
    expect(screen.queryByText('Alpha Raw')).not.toBeInTheDocument()

    // Back to All and sort by Name (A–Z)
    await user.click(screen.getByRole('combobox', { name: 'Filter projects' }))
    await user.click(await screen.findByRole('option', { name: 'All projects' }))
    await user.click(screen.getByRole('combobox', { name: 'Sort projects' }))
    await user.click(await screen.findByRole('option', { name: 'Name (A–Z)' }))
    const items = screen.getAllByRole('listitem')
    expect(items[0]).toHaveTextContent('Alpha Raw')

    // Import from left sidebar dropdown
    await user.click(screen.getByRole('button', { name: 'Import' }))
    await user.click(await screen.findByRole('menuitem', { name: 'Folder…' }))
    await waitFor(() => expect(createFromImport).toHaveBeenCalledWith('folder', null))
  })

  it('keeps inputs interactive while background project list refreshes run', async () => {
    const pendingRefresh = Promise.withResolvers<ProjectSummary[]>()
    vi.spyOn(commands, 'listProjects')
      .mockResolvedValueOnce([makeSummary({ name: 'Existing Project' })])
      .mockReturnValueOnce(pendingRefresh.promise)

    renderStartView()
    expect(await screen.findByText('Existing Project')).toBeInTheDocument()

    const nameInput = screen.getByRole('textbox', { name: 'Project name' })
    await waitFor(() => expect(nameInput).toBeEnabled())

    const refreshPromise = refresh(projectsKey)
    expect(nameInput).toBeEnabled()
    expect(screen.getByText('Existing Project').closest('button')).toBeEnabled()

    pendingRefresh.resolve([
      makeSummary({ name: 'Sent From AnymeX' }),
      makeSummary({ name: 'Existing Project' }),
    ])
    await refreshPromise
    expect(await screen.findByText('Sent From AnymeX')).toBeInTheDocument()
  })
})
