class Slice(object):
  def __init__(self, id, F, C, B, t, ht):
    self._id = id
    self._F = F
    self._C = C
    self._B = B
    self._t = t
    self._ht = ht
    self._realized = False
  def to_dict(self) -> dict:
    return {
      'Slice_id': self._id,
      'SFC': self._F,
      'VNFs CPU Capacity': self._C,
      'VNFs Bandwidth Capacity': self._B,
      'Arrival Time': self._t,
      'Holding Time': self._ht
    }
  """Define getter functions"""
  def get_id(self) -> int:
    return self._id
  def get_F(self) -> set:
    return self._F
  def get_C(self) -> dict[int, int]:
    return self._C
  def get_B(self) -> dict[tuple[int, int], int]:
    return self._B
  def get_t(self) -> int:
    return self._t
  def get_ht(self) -> int:
    return self._ht
  def get_one(self, t: int) -> bool:
    return self._t <= t and t < self._t + self._ht
  def get_active_times(self, t: int) -> list[int]:
     if self.get_one(t):
       return  list(range(0, self._t + self._ht - t))
     elif t < self._t:
         return list(range(self._t - t, self._t + self._ht - t))
     else:
       return []
  def get_reconfig_times(self, t: int) -> list[int]:
    if self.get_one(t - 1):
      return  list(range(0, self._t + self._ht - t))
    elif t - 1 < self._t:
      return list(range(self._t + 1 - t, self._t + self._ht - t))
    else:
      return []
  """Define setter functions"""
  def set_ht(self, val: int):
    self._ht = val
  def set_t(self, val: int):
    self._t = val

class URLLC(Slice):
  def __init__(self, id, F, C, B, t, ht):
    super().__init__(id, F, C, B, t, ht)
    self._d_max = 25
    self._pr = 3
  def to_dict(self):
    return {**super().to_dict(),        
           **{
             'End-to-end Delay':self._d_max, 
             'Prioriy':self._pr_s}
    }
  def get_d_max(self) -> int:
    return self._d_max
  def get_pr(self) -> int:
    return self._pr

class EMBB(Slice):
  def __init__(self, id, F, C, B, t, ht):
    super().__init__(id, F, C, B, t, ht)
    self._d_max = 50
    self._pr = 2.4
  def to_dict(self):
    return {**super().to_dict(), 
            **{
              'End-to-end Delay':self._d_max, 
              'Prioriy':self._pr_s
            }
    }
  def get_d_max(self) -> int:
    return self._d_max
  def get_pr(self) -> int:
    return self._pr

