from __future__ import annotations
from pathlib import Path
import re
import tempfile
import unittest
import json
import numpy as np

from gaps import leaf_geometry as geom,leaf_frames as view,surface_views as sv


class TurnInspection(unittest.TestCase):
    def setUp(self):
        self.vol = geom.Phantom()
        self.sheet = self.vol.surface()

    def test_spiral(self):
        c = geom.Domain()
        self.assertEqual(c.shape,(651,1921))
        z,w = c.spiral(c.rows-1,c.columns-1)
        self.assertEqual(z,4450)
        self.assertEqual(w,51.125)
        p = c.points(0,c.columns,18.5).astype(float)
        np.testing.assert_allclose(p[:,0],1850.)
        turn = np.unwrap(np.arctan2(p[:,1],p[:,2]))/(2.*np.pi)
        np.testing.assert_allclose(turn,np.arange(c.columns)/1536.-.125,atol=1.e-7)
        np.testing.assert_allclose(np.linalg.norm(p[:,1:],axis=1)/18.5,50.+turn,atol=4.e-6)
        with self.assertRaises(ValueError):
            geom.Domain(angular=999)

    def test_periodic(self):
        v = self.vol
        pts = np.stack([np.arange(200.,390.),np.zeros(190)+v.axis,
                        np.arange(120.,310.)],-1)
        np.testing.assert_allclose(v.sample(pts-[0.,1.e-8,0.]),
                                   v.sample(pts+[0.,1.e-8,0.]),atol=3.e-5)

    def test_atlas_texture(self):
        p = self.sheet.before[20:40,50:81]
        whole = sv.Texture(np.ones(p.shape[:2],bool),3)
        expected = self.vol.sample(whole.positions(p)).reshape(whole.shape)
        result = view.overview(p,self.vol,3,tile=(7,11))
        np.testing.assert_allclose(result,expected,atol=3.e-6)

    def test_exact_sections(self):
        # Compare to the exhaustive global slice, including the overlap on either side.
        origin = np.array([143,439])
        grid = self.sheet.after
        indices = sv.faces(np.ones(grid.shape[:2],bool))
        index = view.Cuts(grid,(9,15))
        def canonical(lines):
            return sorted(map(tuple,lines.reshape(-1,4)))
        for z in (351,352,357.1,899):
            all_lines = sv.cross_section(grid,indices,z)-origin[::-1]+.5
            selected = all_lines[(all_lines.max(1)>=0.).all(1)&(all_lines.min(1)<=205).all(1)]
            output = index.lines(z,origin,205)
            if z<800:
                self.assertGreater(len(output),8)
            self.assertEqual(canonical(selected),canonical(output))

    def test_archive_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"new.npz"
            self.sheet.save(path,dict(test=True))
            other,tag = geom.Sheet.load(path)
            with self.assertRaises(FileExistsError):
                self.sheet.save(path,{})
        self.assertEqual(tag,dict(test=True))
        for k in ("before","after","turns"):
            np.testing.assert_array_equal(getattr(other,k),getattr(self.sheet,k))
        self.assertEqual(other.domain,self.sheet.domain)
        other.turns[10,3] = np.nan
        with self.assertRaises(ValueError):
            other.check()

    def test_geometry(self):
        s = self.sheet
        stats = geom.properties(s)
        self.assertEqual(stats["triangles"],2*(s.domain.rows-1)*(s.domain.columns-1))
        self.assertEqual(stats["opposed"],0)
        self.assertGreater(stats["half_turn"],0)
        self.assertEqual(stats["degenerate"],[0,0])
        np.testing.assert_allclose(abs(s.turns)*self.vol.pitch,
                                   np.linalg.norm(s.after-s.before,axis=-1),atol=1.e-4)
        self.assertEqual(len(view.stencil(s,7,15,(24,32))),105)

    def test_document(self):
        title = "</script><h3>escaped</h3>"
        d = view.compose(self.sheet,self.vol,title,rows=1,cols=1,half=(7,9),width=96,
                         step=1,scale=2,depth=(0,),planes=(-4,0,4))
        text = view.page(d)
        self.assertNotIn(title,text)
        block = re.search('id="study">(.+?)</script>',text).group(1)
        restored = json.loads(block)
        self.assertEqual(restored["title"],title)
        self.assertEqual(restored["sites"][0]["index"],[72,220])
        self.assertTrue(all(v.startswith("data:image/png;base64,") for v in restored["maps"]))
        here = restored["sites"][0]["xy"][1]
        self.assertEqual(here["z"],356)
        self.assertGreater(min(map(len,here["lines"])),0)
        with self.assertRaises(ValueError):
            view.stencil(self.sheet,689,1,(8,8))

    def test_tiled_real_adapter(self):
        from delivery.ox_volume import CT
        rng = np.random.default_rng(88)
        ct = CT.__new__(CT)
        ct.shape = 259,263,288
        array = rng.integers(0,255,size=ct.shape,dtype=np.uint8)
        def block(k):
            orig = np.array(k)*128
            return array[tuple(slice(i,i+128) for i in orig)]
        ct.block = block
        p = np.vstack([rng.uniform([2.,2.,2.],np.array(ct.shape)-2.,(271,3)),
                       np.array([[0.,0.,0.],[258.,262.,287.],[127.25,127.4,127.6]])])
        import scipy.ndimage as ndi
        a = ndi.map_coordinates(array,p.T,order=1,prefilter=False,output=np.float32)
        np.testing.assert_allclose(ct.sample(p),a,atol=1.e-5)
        with self.assertRaises(ValueError):
            ct.sample(np.array([[-.1,0.,0.]]))


if __name__=="__main__":
    unittest.main()
