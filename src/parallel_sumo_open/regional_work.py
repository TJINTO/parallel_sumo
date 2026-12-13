"""Validated, profiled native-step work in seconds per physical feature unit."""
from __future__ import annotations

import json
import math
from pathlib import Path

FEATURES=['vehicles','lane_vehicles','speed','occupied_lanes','junction_approaches',
          'due_pending','native_buffer','edge_events']


class RegionWorkModel:
    def __init__(self,coefficients):
        values=tuple(float(v) for v in coefficients)
        if len(values)!=len(FEATURES) or any(not math.isfinite(v) or v<0 for v in values):
            raise ValueError('Work coefficients must be eight finite nonnegative values')
        self.coefficients=values

    @classmethod
    def read(cls,path):
        data=json.loads(Path(path).read_text(encoding='utf-8'))
        if data.get('schema_version')!=1 or data.get('feature_names')!=FEATURES:
            raise ValueError('Unknown work model schema or feature order')
        return cls(data['coefficients'])

    def cost(self,features):
        if len(features)!=len(self.coefficients):
            raise ValueError('Work feature size differs from the model')
        return math.fsum(c*v for c,v in zip(self.coefficients,features))

    def free_flow_cost(self,lanes,speed,junction_degree,length):
        speed=max(.1,speed)
        length=max(.1,length)
        approach=min(1.0,max(20.0,3*speed)/length)
        return self.cost((1,lanes,speed,1,junction_degree*approach,0,0,speed/length))
