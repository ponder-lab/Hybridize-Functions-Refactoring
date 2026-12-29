package edu.cuny.hunter.hybridize.ui.handlers;

import static edu.cuny.hunter.hybridize.core.utils.Util.getFunctionDefinitions;

import java.io.IOException;
import java.util.Set;

import org.eclipse.core.commands.AbstractHandler;
import org.eclipse.core.commands.ExecutionEvent;
import org.eclipse.core.commands.ExecutionException;
import org.eclipse.core.resources.IFile;
import org.eclipse.core.resources.IResource;
import org.eclipse.core.runtime.CoreException;
import org.eclipse.jface.text.ITextSelection;
import org.eclipse.jface.viewers.ISelection;
import org.eclipse.ui.IEditorPart;
import org.eclipse.ui.handlers.HandlerUtil;
import org.eclipse.ui.ide.IDE;

import edu.cuny.hunter.hybridize.core.analysis.FunctionDefinition;

/**
 * Invokes the refactoring from the Python editor, on the functions its cursor or text selection names
 * (https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1414): the innermost function enclosing the selected lines;
 * otherwise the functions they overlap; otherwise, when they touch no function, every function in the file.
 */
public class HybridizeFunctionEditorHandler extends AbstractHandler {

	@Override
	public Object execute(ExecutionEvent event) throws ExecutionException {
		IEditorPart editor = HandlerUtil.getActiveEditorChecked(event);
		IFile file = editor.getEditorInput().getAdapter(IFile.class);

		if (file == null)
			throw new ExecutionException("The editor's input is not a workspace file: " + editor.getEditorInput() + ".");

		// The functions are read from the file as saved, so unsaved edits would put the selected lines out of step with them.
		if (editor.isDirty() && (!IDE.saveAllEditors(new IResource[] { file }, true) || editor.isDirty()))
			return null;

		ISelection selection = HandlerUtil.getCurrentSelectionChecked(event);

		if (!(selection instanceof ITextSelection textSelection))
			throw new ExecutionException("Can't extract a text selection: " + selection + ".");

		Set<FunctionDefinition> functions;

		try {
			// The editor numbers lines from 0 and the parser from 1. A selection whose lines the editor can't give names the whole file.
			if (textSelection.getStartLine() < 0 || textSelection.getEndLine() < 0)
				functions = getFunctionDefinitions((IResource) file);
			else
				functions = getFunctionDefinitions(file, textSelection.getStartLine() + 1, textSelection.getEndLine() + 1);
		} catch (CoreException | IOException e) {
			throw new ExecutionException("Unable to get functions from the editor's selection.", e);
		}

		HybridizeFunctionHandler.startRefactoring(functions, event);
		return null;
	}
}
