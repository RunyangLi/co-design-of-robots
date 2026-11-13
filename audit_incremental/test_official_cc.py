"""CPU equivalence tests for the official CC engine (never production mutation)."""
from __future__ import annotations
import ast
import contextlib
import io
import itertools
import json
from pathlib import Path
import random
import sqlite3
import time
import unittest

import networkx as nx
import numpy as np

from audit_incremental.official_cc import OfficialCCEngine, build_components
from derl.utils import similarity as official

ROOT = Path(__file__).resolve().parents[1]


def original_selection(components, target, rng):
    """Execute the original selection AST, rather than a copied rewrite."""
    module = ast.parse((ROOT/'derl/tools/evolution.py').read_text())
    function = next(node for node in module.body if isinstance(node,ast.FunctionDef) and node.name=='create_init_unimals')
    statements=[]; started=False
    for statement in function.body:
        if isinstance(statement,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='cc' for t in statement.targets):
            started=True
            continue
        if not started: continue
        if isinstance(statement,ast.For) and isinstance(statement.target,ast.Name) and statement.target.id=='unimal':
            break
        statements.append(statement)
    assert statements and isinstance(statements[-1],ast.If)
    compiled=compile(ast.Module(body=statements,type_ignores=[]),str(ROOT/'derl/tools/evolution.py'),'exec')
    namespace={'cc':components,'init_pop_size':target,'random':rng}
    with contextlib.redirect_stdout(io.StringIO()):exec(compiled,namespace)
    return namespace


def compare(records,targets=(0,1,2)):
    predicate=official.is_same_morphology
    pairs=list(itertools.combinations(range(len(records)),2))
    pair_ids=[(records[i][0],records[j][0]) for i,j in pairs]
    flags=[predicate(records[i][1],records[j][1]) for i,j in pairs]
    graph=official.create_graph(pair_ids,flags)
    expected=list(nx.connected_components(graph))
    engine=build_components(records,predicate=predicate,block_size=2)
    actual=engine.components()
    assert [set(c) for c in actual]==expected, (actual,expected)
    labels=np.full(len(records),-1,dtype=np.int64)
    for group in expected:
        positions=[i for i,(identity,_) in enumerate(records) if identity in group]
        labels[positions]=min(positions)
    np.testing.assert_array_equal(engine.component_labels(),labels)
    for target in targets:
        rng1=random.Random(41387);rng2=random.Random(41387)
        reference=original_selection(expected,target,rng1)
        result=engine.select(target=target,rng=rng2)
        removed=set(reference['unimals_to_remove'])
        selected=[identity for identity,_ in records if identity not in removed]
        assert result['selected_ids']==selected,(target,result['selected_ids'],selected)
        assert result['removed_ids']==reference['unimals_to_remove']
        assert result['official_keep_worklist']==reference['unimals_to_keep']
        assert result['padding_count']==reference['padding_count']
        assert rng1.getstate()==rng2.getstate()
    return engine, int(sum(flags))


class TestOfficialCC(unittest.TestCase):
    def test_chain_retains_nonrepresentative_bridge(self):
        records=[]
        for i,x in enumerate((0.,.15,.30)):
            matrix=np.zeros((1,9));matrix[0,0]=x
            records.append(('0-'+str(i)+'-chain',matrix))
        engine,edges=compare(records,(1,2,3))
        self.assertEqual(edges,2)
        self.assertEqual(len(engine.components()),1)
        self.assertEqual(engine.stats['bridging_unions'],2)

    def test_late_bridge_merges_previously_separate_components(self):
        records=[]
        for i,x in enumerate((0.,.30,.15)):
            matrix=np.zeros((1,9));matrix[0,0]=x
            records.append(('0-'+str(i)+'-latebridge',matrix))
        engine,edges=compare(records,(1,2,3))
        self.assertEqual(edges,2)
        self.assertEqual(len(engine.components()),1)

    def test_representative_string_sort_is_not_numeric(self):
        engine,_=compare([('0-2-x',np.zeros((1,9))),('0-10-x',np.zeros((1,9)))],(1,2))
        result=engine.select(1,rng=random.Random(1))
        self.assertEqual(result['representatives'],['0-10-x'])

    def test_exact_clones_and_row_permutations(self):
        a=np.array([[0.1]*9,[0.7]*9])
        b=np.array([[0.3]*9,[0.9]*9])
        records=[('0-0-a',a),('0-1-a',a.copy()),('0-2-a',b),
                 ('0-3-a',a[::-1]),('0-4-a',b.copy()),('0-5-a',a.copy())]
        engine,_=compare(records,(1,2,4,6))
        self.assertEqual(engine.stats['unique_ordered_orientation_groups'],3)
        self.assertEqual(len(engine.ids),6)

    def test_descriptor_collision_is_not_equivalence(self):
        a=np.array([[0.]*9,[1.]*9])
        b=np.array([[0.,1.,0.,1.,0.,1.,0.,1.,0.],[1.,0.,1.,0.,1.,0.,1.,0.,1.]])
        engine,_=compare([('0-0-x',a),('0-1-x',b),('0-2-x',a.copy())],(1,2,3))
        self.assertEqual(len(engine.components()),2)

    def test_threshold_neighbors(self):
        for value in [np.nextafter(.2,0),.2,np.nextafter(.2,np.inf)]:
            a=np.zeros((1,9));b=a.copy();b[0,0]=value
            compare([('0-0-a',a),('0-1-a',b)],(1,2))

    def test_directed_argument_roundoff_safety(self):
        a=np.zeros((1,9));b=a.copy();b[0,0]=.1
        def directional(old,new):
            return bool(np.linalg.norm(old-new)<.2 and old[0,0]>=new[0,0])
        # A->B false; B->later exact A-copy true. Compression must not miss it.
        engine=build_components([('0-0-a',a),('0-1-b',b),('0-2-a',a.copy())],predicate=directional,block_size=1)
        self.assertEqual(len(engine.components()),1)

    def test_out_of_bound_uses_complete_fallback(self):
        a=np.zeros((65,9));b=a.copy();b[0,0]=.1
        compare([('0-0-a',a),('0-1-a',b),('0-2-a',a.copy())],(1,2,3))

    def test_literal_empty_singleton_graph_edge_case(self):
        compare([],targets=(0,1))
        compare([('0-0-a',np.zeros((1,9)))],targets=(0,1))

    def test_does_not_consume_global_rng_before_selection(self):
        random.seed(87121);before=random.getstate()
        build_components([('0-0-a',np.zeros((1,9))),('0-1-a',np.ones((1,9)))],predicate=official.is_same_morphology,block_size=1)
        self.assertEqual(before,random.getstate())

    def test_interrupt_requires_rebuild(self):
        def callback(value):
            if value['bodies']>=128:raise RuntimeError('test stop')
        engine=OfficialCCEngine(predicate=official.is_same_morphology,progress=callback,block_size=8)
        with self.assertRaises(RuntimeError):
            for i in range(128):engine.add('0-'+str(i)+'-same',np.zeros((2,9)))
        with self.assertRaises(RuntimeError):engine.component_labels()

    def test_exact_string_key_tie_fails_instead_of_inventing_order(self):
        engine=build_components([('0-1-a',np.zeros((1,9))),('0-1-b',np.zeros((1,9)))],predicate=official.is_same_morphology)
        with self.assertRaises(ValueError):engine.select(1,rng=random.Random(1))

    def test_real_cached_512_full_graph(self):
        source=ROOT/'audit_incremental/previous_orientation/ledger_snapshot.sqlite3'
        connection=sqlite3.connect('file:'+str(source)+'?mode=ro',uri=True)
        rows=connection.execute('SELECT body_id,nlimbs,orientations FROM candidates ORDER BY sequence LIMIT 512').fetchall()
        connection.close()
        records=[(identity,np.frombuffer(blob,dtype=np.float64).reshape(n,9)) for identity,n,blob in rows]
        engine,edges=compare(records,targets=(10,256,512))
        self.assertEqual(len(engine.ids),512)
        print(json.dumps({'real_fixture_bodies':512,'original_all_pairs':512*511//2,
                          'true_edges':edges,'component_count':len(engine.components()),'engine_stats':engine.stats}),flush=True)


if __name__=='__main__':unittest.main(verbosity=2)
