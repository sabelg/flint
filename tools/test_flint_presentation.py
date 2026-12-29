import sqlite3
import unittest
from flint_presentation import android, android_sql, chrome, intervals

class FrameFeedbackTests(unittest.TestCase):
    def test_unavailable_is_not_a_callback(self):
        capture=[dict(name="flint-start",ts=1),dict(name="flint-end",ts=40001),
                 dict(name="AnimationFrame",ts=10000)]
        self.assertEqual(chrome(capture)["tracks"],[])
        self.assertIsNone(intervals([])["hz"])

    def test_unique_viz_timestamps(self):
        events=[dict(name="flint-start",ts=1),dict(name="flint-end",ts=60000)]
        events+=[dict(name="Display::FrameDisplayed",ph="I",pid=3,tid=9,ts=t)
                 for t in [0,1000,1000,17000,50000,61000]]
        track,=chrome(events)["tracks"]
        self.assertEqual((track["events"],track["p95_ms"],track["over25ms"]),(3,33,1))

    def test_surface_links_to_display(self):
        db=sqlite3.connect(":memory:")
        db.row_factory=sqlite3.Row
        db.executescript("""
            CREATE TABLE process(upid, name);
            INSERT INTO process VALUES(1,'/system/bin/surfaceflinger'),(2,'com.android.chrome');
            CREATE TABLE actual_frame_timeline_slice(upid,ts,dur,display_frame_token,
              surface_frame_token,layer_name,present_type,jank_type);
            INSERT INTO actual_frame_timeline_slice VALUES
              (2,1,333,40,1,'tab','On-time Present','None'),
              (2,10000000,777,41,2,'tab','Late Present','App Deadline Missed'),
              (2,30000000,777,42,3,'tab','Dropped Frame','None'),
              (1,0,5000000,40,0,NULL,NULL,NULL),
              (1,20000000,5000000,41,0,NULL,NULL,NULL);
        """)
        rows=[{k:str(row[k]) for k in row.keys()} for row in db.execute(android_sql("com.android.chrome"))]
        result=android(rows)["layers"]["tab"]
        self.assertEqual((result["hz"],result["dropped"],result["janky"]),(50,1,1))
        db.close()

if __name__=="__main__":
    unittest.main()
