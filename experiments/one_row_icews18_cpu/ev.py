import types,torch
Q='experiments/question_list/'; src=''.join(open(Q+f).read() for f in('lib_logcl.py','lib_lists.py','lib_controls.py')); exec(compile(src,'ev','exec'))
