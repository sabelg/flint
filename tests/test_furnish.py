"""Exercise planning and job recovery through the installed CLI entry point."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
CLI=[sys.executable,ROOT/"tools/flint_cli.py","furnish"]
ASSETS=ROOT/"examples/art_gallery/fern-stall/assets"


class FurnishingTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.adapter=self.folder/"adapter"
        self.adapter.write_text("""#!/usr/bin/env python3
import json,shutil,sys
from pathlib import Path
p=json.load(sys.stdin)
root=Path(__file__).parent
verb=sys.argv[1]
job=root/(p['key']+'.job')
if verb=='quote':
    result={'credits':3,'idempotent':True}
elif verb=='lookup':
    result={'job_id':job.read_text() if job.exists() else None}
elif verb=='submit':
    assert p['max_credits']==3
    with (root/'charges').open('a') as log:log.write(p['key']+'\\n')
    job.write_text(p['key'][:16])
    if (root/'interrupt').exists():
        (root/'interrupt').unlink()
        sys.exit('Simulated lost acknowledgement')
    result={'job_id':job.read_text()}
elif verb=='collect':
    assert p['job_id']==job.read_text()
    if (root/'pending').exists():
        (root/'pending').unlink()
        result={'status':'pending'}
    else:
        mesh='canister' if p['asset']['variant']==2 else 'crate'
        shutil.copyfile(root/(mesh+'.glb'),p['output_path'])
        result={'status':'ready'}
print(json.dumps(result))
""")
        self.adapter.chmod(0o755)
        for asset in ["canister","crate"]:
            (self.folder/(asset+".glb")).symlink_to(ASSETS/(asset+".glb"))
        self.cache=self.folder/"cache"
        self.out=self.folder/"demo"

    def cli(self,*args,ok=True):
        run=subprocess.run([*CLI,*args],capture_output=True,text=True)
        self.assertEqual(run.returncode==0,ok,run.stdout+run.stderr)
        return run.stdout if ok else run.stderr

    def test_native_trial(self):
        p=json.loads(self.cli("plan"))
        self.assertEqual(p["solver"],"flint.procedural.layout_solver")
        self.assertEqual(p["credits"],0)
        self.assertTrue(p["keepAisle"])
        self.assertEqual([(a["count"],a["source"]) for a in p["assets"]],[(2,"catalog"),(1,"primitive")])
        props=p["layout"]["placements"]
        self.assertEqual([i["surface"] for i in props if i["asset"]=="lantern"],["shelf","shelf"])
        self.assertEqual(next(i["position"] for i in props if i["asset"]=="crate"),[0,0,0])
        self.assertIn("no free space",self.cli("build","--brief","Set ten matching crates under the counter","--out",self.out,ok=False))
        self.assertFalse(self.out.exists())

    def test_resume_without_second_charge(self):
        scope=["--brief","Put two different boxes on the counter","--provider","test","--cache",self.cache]
        plan=json.loads(self.cli("plan",*scope))
        self.assertEqual([a["variant"] for a in plan["assets"]],[1,2])
        self.assertFalse(self.cache.exists())
        build=["build",*scope,"--out",self.out,"--adapter",self.adapter,"--wait-seconds","0"]
        self.assertIn("above",self.cli(*build,"--max-credits","5",ok=False))
        self.assertFalse((self.folder/"charges").exists())
        (self.folder/"interrupt").touch()
        self.assertIn("lost acknowledgement",self.cli(*build,"--max-credits","6",ok=False))
        (self.folder/"pending").touch()
        self.assertIn("pending",self.cli(*build,"--max-credits","6",ok=False))
        self.assertFalse(self.out.exists())
        self.cli(*build,"--max-credits","6")
        charges=(self.folder/"charges").read_text().splitlines()
        self.assertEqual(len(charges),2)
        self.assertEqual(len(set(charges)),2)
        plan=json.loads(self.cli("plan",*scope))
        self.assertTrue(plan["ready"])
        self.assertEqual(plan["credits"],0)
        project=json.loads((self.out/"project.json").read_text())
        generated=[a for a in project["assets"] if a.get("source")=="provider-cache"]
        self.assertEqual(len({a["sha256"] for a in generated}),2)
        self.assertTrue(all((self.out/a["mesh"]).is_file() for a in generated))
        self.cli("build",*scope,"--out",self.folder/"reused")
        self.assertEqual((self.folder/"charges").read_text().splitlines(),charges)

    def test_matching_generation(self):
        brief="Add three matching boxes on the floor"
        plan=json.loads(self.cli("plan","--brief",brief))
        self.assertEqual([(a["asset"],a["count"]) for a in plan["assets"]],[("box",3)])
        self.cli("build","--brief",brief,"--provider","test","--adapter",self.adapter,
                 "--max-credits","3","--cache",self.cache,"--out",self.out)
        layout=json.loads((self.out/"layout.json").read_text())
        self.assertEqual(len([p for p in layout["placements"] if p["asset"]=="box"]),3)
        self.assertEqual(len((self.folder/"charges").read_text().splitlines()),1)


if __name__=="__main__":
    unittest.main()
