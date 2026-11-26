import multiprocessing,time,tempfile,unittest
from pathlib import Path
from revision.task_store import Store,lock

def cache_worker(root,ready,computing,release,queue):
    ready.set()
    try:
        def compute(out):
            with (Path(root)/'compute_count.txt').open('a') as f:f.write('compute\n')
            computing.set()
            if not release.wait(20):raise RuntimeError('test release timeout')
            return 77
        queue.put({'value':Store(root).get({'same':'shared_cache'},compute)})
    except BaseException as e:queue.put({'error':str(e)})

class CacheConcurrencyTests(unittest.TestCase):
    def test_two_processes_wait_and_compute_once(self):
        ctx=multiprocessing.get_context('spawn')
        with tempfile.TemporaryDirectory() as root:
            release=ctx.Event();computing=ctx.Event();ready1=ctx.Event();ready2=ctx.Event();queue=ctx.Queue()
            first=ctx.Process(target=cache_worker,args=(root,ready1,computing,release,queue))
            second=ctx.Process(target=cache_worker,args=(root,ready2,computing,release,queue))
            try:
                first.start();self.assertTrue(computing.wait(20))
                second.start();self.assertTrue(ready2.wait(20));time.sleep(.3);release.set()
                self.assertEqual(queue.get(timeout=20),{'value':77});self.assertEqual(queue.get(timeout=20),{'value':77})
                first.join(10);second.join(10)
                self.assertEqual(first.exitcode,0);self.assertEqual(second.exitcode,0)
                self.assertEqual((Path(root)/'compute_count.txt').read_text().splitlines(),['compute'])
            finally:
                release.set()
                for p in (first,second):
                    if p.pid and p.is_alive():p.terminate();p.join(5)
                queue.close()

    def test_killed_owner_allows_recovery(self):
        ctx=multiprocessing.get_context('spawn')
        with tempfile.TemporaryDirectory() as root:
            release=ctx.Event();computing=ctx.Event();ready=ctx.Event();queue=ctx.Queue()
            p=ctx.Process(target=cache_worker,args=(root,ready,computing,release,queue))
            try:
                p.start();self.assertTrue(computing.wait(20));p.terminate();p.join(10)
                self.assertEqual(Store(root).get({'same':'shared_cache'},lambda out:88),88)
            finally:
                if p.is_alive():p.terminate();p.join(5)
                queue.close()

    def test_execution_lock_remains_exclusive(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/'execution.lock.json'
            with lock(p):
                with self.assertRaisesRegex(RuntimeError,'잠금'):
                    with lock(p):pass
