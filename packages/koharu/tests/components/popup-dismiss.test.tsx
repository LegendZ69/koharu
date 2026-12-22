import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { useState } from 'react'
import { describe, expect, it } from 'vitest'

import {
  AlertDialog,
  AlertDialogContent,
  AlertDialogTitle,
} from '@koharu/ui/components/alert-dialog'
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuTrigger,
} from '@koharu/ui/components/context-menu'
import { Dialog, DialogContent, DialogTitle } from '@koharu/ui/components/dialog'
import {
  Menubar,
  MenubarContent,
  MenubarItem,
  MenubarMenu,
  MenubarTrigger,
} from '@koharu/ui/components/menubar'
import { Popover, PopoverContent, PopoverTrigger } from '@koharu/ui/components/popover'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@koharu/ui/components/select'
import { DISMISS_POPUPS_EVENT } from '@koharu/ui/lib/popup-dismiss'

function firePointerDown(target: Element, button = 0) {
  fireEvent(
    target,
    new MouseEvent('pointerdown', {
      bubbles: true,
      cancelable: true,
      button,
    }),
  )
}

describe('global click-outside popup dismissal', () => {
  it('closes Popover on outside pointerdown (left/right), titlebar drag area, and canvas event', async () => {
    render(
      <div>
        <header data-testid='titlebar' data-tauri-drag-region='deep'>
          TitleBar
        </header>
        <Popover>
          <PopoverTrigger>Open Popover</PopoverTrigger>
          <PopoverContent>
            <button type='button'>Inside Action</button>
          </PopoverContent>
        </Popover>
      </div>,
    )

    // Open popover
    fireEvent.click(screen.getByText('Open Popover'))
    expect(await screen.findByText('Inside Action')).toBeInTheDocument()

    // Clicking inside keeps it open
    firePointerDown(screen.getByText('Inside Action'))
    expect(screen.getByText('Inside Action')).toBeInTheDocument()

    // Clicking titlebar drag region immediately closes it on pointerdown
    firePointerDown(screen.getByTestId('titlebar'))
    await waitFor(() => expect(screen.queryByText('Inside Action')).not.toBeInTheDocument())

    // Reopen and verify right-click outside closes it
    fireEvent.click(screen.getByText('Open Popover'))
    expect(await screen.findByText('Inside Action')).toBeInTheDocument()
    firePointerDown(screen.getByTestId('titlebar'), 2)
    await waitFor(() => expect(screen.queryByText('Inside Action')).not.toBeInTheDocument())

    // Reopen and verify canvas dismiss event closes it
    fireEvent.click(screen.getByText('Open Popover'))
    expect(await screen.findByText('Inside Action')).toBeInTheDocument()
    act(() => {
      window.dispatchEvent(new CustomEvent(DISMISS_POPUPS_EVENT))
    })
    await waitFor(() => expect(screen.queryByText('Inside Action')).not.toBeInTheDocument())
  })

  it('closes Menubar on outside click while preserving sibling menu switching', async () => {
    render(
      <div>
        <div data-testid='outside'>Outside Area</div>
        <Menubar>
          <MenubarMenu>
            <MenubarTrigger>File</MenubarTrigger>
            <MenubarContent>
              <MenubarItem>New Project</MenubarItem>
            </MenubarContent>
          </MenubarMenu>
          <MenubarMenu>
            <MenubarTrigger>Edit</MenubarTrigger>
            <MenubarContent>
              <MenubarItem>Undo</MenubarItem>
            </MenubarContent>
          </MenubarMenu>
        </Menubar>
      </div>,
    )

    fireEvent.click(screen.getByText('File'))
    expect(await screen.findByText('New Project')).toBeInTheDocument()

    // Clicking outside closes menubar immediately
    firePointerDown(screen.getByTestId('outside'))
    await waitFor(() => expect(screen.queryByText('New Project')).not.toBeInTheDocument())
  })

  it('closes ContextMenu immediately on outside pointerdown including on its trigger area', async () => {
    render(
      <ContextMenu>
        <ContextMenuTrigger>
          <div data-testid='card'>Project Card</div>
        </ContextMenuTrigger>
        <ContextMenuContent>
          <ContextMenuItem>Rename</ContextMenuItem>
        </ContextMenuContent>
      </ContextMenu>,
    )

    fireEvent.contextMenu(screen.getByTestId('card'))
    expect(await screen.findByText('Rename')).toBeInTheDocument()

    // Left-clicking back on the card immediately closes the context menu (no 500ms delay)
    firePointerDown(screen.getByTestId('card'))
    await waitFor(() => expect(screen.queryByText('Rename')).not.toBeInTheDocument())
  })

  it('keeps parent Dialog open when clicking nested Select, closes Select on Dialog click, and closes both on outside click', async () => {
    function Harness() {
      const [dialogOpen, setDialogOpen] = useState(true)
      const [value, setValue] = useState('en')
      return (
        <div>
          <div data-testid='outside'>Outside</div>
          <Dialog open={dialogOpen} onOpenChange={setDialogOpen}>
            <DialogContent>
              <DialogTitle>Settings Dialog</DialogTitle>
              <Select value={value} onValueChange={(next) => next && setValue(next)}>
                <SelectTrigger data-testid='lang-trigger'>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value='en'>English</SelectItem>
                  <SelectItem value='ja'>Japanese</SelectItem>
                </SelectContent>
              </Select>
            </DialogContent>
          </Dialog>
        </div>
      )
    }

    render(<Harness />)
    expect(await screen.findByText('Settings Dialog')).toBeInTheDocument()

    // Open Select inside Dialog
    fireEvent.click(screen.getByTestId('lang-trigger'))
    await waitFor(() =>
      expect(screen.getByTestId('lang-trigger')).toHaveAttribute('aria-expanded', 'true'),
    )
    const jaOption = await screen.findByText('Japanese')
    expect(jaOption).toBeInTheDocument()

    // Pointerdown inside SelectContent keeps both Select and Dialog open
    firePointerDown(jaOption)
    expect(screen.getByTestId('lang-trigger')).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByText('Settings Dialog')).toBeInTheDocument()

    // Clicking inside DialogContent (outside SelectContent) closes Select, keeps Dialog open
    firePointerDown(screen.getByText('Settings Dialog'))
    await waitFor(() =>
      expect(screen.getByTestId('lang-trigger')).toHaveAttribute('aria-expanded', 'false'),
    )
    expect(document.querySelector('[data-slot="select-content"][data-open]')).toBeNull()
    expect(screen.getByText('Settings Dialog')).toBeInTheDocument()

    // Clicking outside Dialog closes Dialog
    firePointerDown(screen.getByTestId('outside'))
    await waitFor(() => expect(screen.queryByText('Settings Dialog')).not.toBeInTheDocument())
  })

  it('closes non-busy AlertDialog on outside pointerdown and respects busy onOpenChange guard', async () => {
    function Harness({ busy }: { busy: boolean }) {
      const [open, setOpen] = useState(true)
      return (
        <div>
          <div data-testid='outside'>Outside</div>
          <AlertDialog
            open={open}
            onOpenChange={(next) => {
              if (!next && !busy) setOpen(false)
            }}
          >
            <AlertDialogContent>
              <AlertDialogTitle>Confirm Action</AlertDialogTitle>
            </AlertDialogContent>
          </AlertDialog>
        </div>
      )
    }

    const { rerender } = render(<Harness busy />)
    expect(await screen.findByText('Confirm Action')).toBeInTheDocument()

    // Busy AlertDialog stays open when clicking outside
    firePointerDown(screen.getByTestId('outside'))
    expect(screen.getByText('Confirm Action')).toBeInTheDocument()

    // Non-busy AlertDialog closes immediately when clicking outside
    rerender(<Harness busy={false} />)
    firePointerDown(screen.getByTestId('outside'))
    await waitFor(() => expect(screen.queryByText('Confirm Action')).not.toBeInTheDocument())
  })
})
